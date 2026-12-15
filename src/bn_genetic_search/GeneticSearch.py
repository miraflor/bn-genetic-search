"""Evolutionary Bayesian-network structure learning using pgmpy + DEAP.

The public API deliberately follows pgmpy's current causal-discovery naming.
DEAP supplies the generic evolutionary operators; this package supplies the
Bayesian-network-specific representation, feasible initialization, constraint
handling, cycle repair, scoring bridge, and research diagnostics.

Where to find what
------------------
This file holds the estimator class and the evolutionary loop (paper,
Section 3.4). The parts that it calls are in their own files:

    _encoding.py        chromosome <-> graph                      (Section 3.1)
    _constraints.py     the hard constraints; what "feasible" means
    _initialization.py  the first population                      (Section 3.2)
    _repair.py          cycle repair                              (Section 3.3)
    _rng.py             one random stream per stochastic role
    _deap.py            the DEAP operators: select, mate, mutate
    _pgmpy_compat.py    differences between pgmpy versions

How one fit runs
----------------
``_fit`` is the whole search; start reading there. It calls one method for
each step, and the methods follow it in this file in the same order:

    _check_settings          Are the constructor arguments valid?
    _build_score             The pgmpy score that the search maximizes.
    _read_expert_knowledge   The hard constraints, as sets of edges.
    _prepare_search          Repair settings, counters, DEAP objects.
    _first_population        Generation zero.
    _evolve                  The later generations, with early stopping.
    _next_generation         One generation: select, cross over, mutate,
                             repair, score.
    _store_result            The fitted attributes.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from statistics import fmean

import numpy as np
import pandas as pd
from deap import tools
from joblib import Parallel, delayed
from pgmpy import config
from pgmpy.base import DAG
from pgmpy.causal_discovery import ExpertKnowledge, HillClimbSearch
from pgmpy.structure_score import BaseStructureScore, get_scoring_method
from tqdm.auto import trange

from ._constraints import Constraints
from ._deap import make_toolbox
from ._encoding import code_length, decode_code, encode_dag
from ._initialization import sample_feasible_code, sample_raw_repaired_code
from ._pgmpy_compat import (
    BaseCausalDiscovery,
    adjacency_matrix,
    data_types_of,
    edge_sets,
    private_copy,
    to_pgmpy_dag,
)
from ._repair import RepairStats, pairwise_mutual_information, repair_code, repair_graph
from ._rng import RandomStreams, isolated_global_random, make_random_streams


@dataclass(frozen=True)
class GenerationRecord:
    """Compact per-generation diagnostics stored in :attr:`history_`."""

    # 0 for the first population, then 1, 2, ...
    generation: int
    # Best and mean structure score in the population of this generation.
    best_score: float
    mean_score: float
    # How many different scores and different chromosomes the population holds.
    unique_scores: int
    unique_structures: int
    # How many different chromosomes have been scored since the fit started.
    cache_size: int


def _require(condition: bool, message: str) -> None:
    """Raise ``ValueError(message)`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(message)


class GeneticSearch(BaseCausalDiscovery):
    """Score-based causal discovery using evolutionary search over BN structures.

    ``GeneticSearch`` is a modernized descendant of a 2022 pgmpy+DEAP research
    implementation. It retains three ideas that are important for the associated
    paper: (i) direct ternary encoding of unordered node pairs, (ii) initialization
    directly in the feasible DAG space, and (iii) cycle-localized repair that can
    choose the weakest mutual-information edge and safely reverse it before
    falling back to deletion. Required/forbidden edges are treated as hard search-
    space constraints throughout initialization and repair.

    Generic evolutionary operations are delegated to DEAP. In particular,
    tournament selection, two-point crossover, uniform-integer mutation, fitness
    containers, and Hall-of-Fame tracking are not reimplemented here.

    Parameters
    ----------
    scoring_method : str or BaseStructureScore instance, default=None
        pgmpy structure score to maximize. Accepted strings are whatever the
        installed pgmpy version registers (for discrete data, for example,
        ``"bdeu"`` or ``"bic-d"``).

    start_dag : DAG instance, default=None
        Optional DAG inserted into generation zero after constraint-aware repair.
        The name follows pgmpy's ``HillClimbSearch`` API.

    max_indegree : int or None, default=None
        Maximum number of parents allowed for each variable.

    expert_knowledge : ExpertKnowledge instance, default=None
        pgmpy structural knowledge. Required edges, forbidden edges, temporal
        restrictions, and search-space whitelists are resolved using pgmpy's own
        ``ExpertKnowledge`` conventions.

    return_type : {"dag", "pdag"}, default="pdag"
        Store either the best DAG or its Markov-equivalence-class PDAG/CPDAG in
        :attr:`causal_graph_`.

    initialization : {"feasible_dag", "random_chromosome_repair"}, default="feasible_dag"
        ``"feasible_dag"`` constructs generation-zero DAGs directly under the
        declared constraints, without post-hoc cycle repair. It is not claimed
        to sample uniformly from all admissible DAGs. ``"random_chromosome_repair"``
        creates unconstrained ternary
        chromosomes and repairs them; it is retained principally for the paper's
        initialization ablation.

    population_size : int, default=100
        Number of individuals in each generation.

    crossover_prob : float, default=0.5
        Probability of DEAP two-point crossover for each selected parent pair.

    mutation_prob : float, default=0.2
        Probability of invoking DEAP mutation on an offspring individual.

    gene_mutation_prob : float or None, default=None
        Per-locus probability passed to ``deap.tools.mutUniformInt``. ``None``
        uses ``1 / chromosome_length``.

    tournament_size : int, default=3
        Tournament size passed to ``deap.tools.selTournament``.

    elite_size : int, default=2
        Number of best individuals copied unchanged to the next generation.

    edge_prob : float, default=0.2
        Bernoulli probability for each admissible forward edge during feasible-
        DAG initialization. The raw-chromosome control uses the same value as
        the probability that a pair of variables is adjacent. With ``n``
        variables and no constraints, a graph of generation zero therefore has
        about ``edge_prob * n * (n - 1) / 2`` edges before any repair.

    repair_edge_selection : {"mutual_info", "random"}, default="mutual_info"
        Rule for selecting an edge from a detected directed cycle. The
        ``"mutual_info"`` option is a categorical/discrete-data heuristic and
        is rejected for pgmpy scores that explicitly target continuous or mixed
        data.

    repair_operation : {"delete", "reverse_then_delete"}, default="reverse_then_delete"
        Delete the selected edge immediately, or first try a legal cycle-safe
        reversal and delete only if reversal is not admissible.

    refine : bool, default=False
        If True, run pgmpy's ``HillClimbSearch`` from the best evolutionary DAG.
        This reproduces the historical hybrid option but is deliberately off in
        the repair/initialization ablation experiments.

    epsilon : float, default=1e-4
        Improvement threshold used to reset the early-stopping patience counter.

    patience : int, default=20
        Stop after this many generations without improvement greater than
        ``epsilon``.

    max_iter : int, default=200
        Maximum number of evolutionary generations.

    n_jobs : int, default=1
        Parallel threads used to score previously unseen chromosomes.

    random_state : int or None, default=None
        Master seed. Independent child streams are used for initialization,
        initialization repair, DEAP variation, and evolutionary repair so that
        ablation treatments do not shift unrelated random draws.

    show_progress : bool, default=True
        Show a generation progress bar when pgmpy's global configuration permits.

    Attributes
    ----------
    causal_graph_ : DAG or PDAG
        Learned graph in the requested return type.
    dag_ : DAG
        Best learned DAG before optional conversion to PDAG.
    adjacency_matrix_ : pandas.DataFrame
        Adjacency representation of :attr:`causal_graph_`.
    best_score_ : float
        pgmpy structure score of :attr:`dag_`.
    ga_score_ : float
        Evolutionary score before optional hill-climb refinement.
    history_ : list[GenerationRecord]
        Generation-level search diagnostics.
    n_iter_ : int
        Number of generations that were run after generation zero.
    initial_population_summary_ : dict
        Generation zero in numbers: best and mean score; mean, smallest and
        largest number of edges; number of different structures.
    repair_stats_ : dict
        Aggregate repair mechanism counts.
    initialization_repair_stats_ : dict
        The same counts for generation zero only.
    evolution_repair_stats_ : dict
        The same counts for the later generations only.
    deap_hall_of_fame_ : deap.tools.HallOfFame
        Best DEAP individual(s) seen during search.
    deap_logbook_ : deap.tools.Logbook
        Compact DEAP-native generation log.
    n_score_evaluations_ : int
        Number of unique chromosomes scored outside the cache.
    score_cache_ : dict
        The score of every chromosome scored in this fit; the key is the
        chromosome as a tuple.
    score_ : BaseStructureScore
        The pgmpy score object that the search maximized.
    toolbox_ : deap.base.Toolbox
        The DEAP operators of this fit: ``select``, ``mate`` and ``mutate``.
    variables_ : list
        The variables in the column order of the data. This is the node order
        that gives every locus of a chromosome its meaning.
    n_features_in_ : int
        Number of variables in the fitted data.
    feature_names_in_ : numpy.ndarray
        Variable names seen during fit.

    Notes
    -----
    The ternary representation, random DAG generation in general, hard structural
    restrictions, and generic genetic algorithms all have prior art. The paper
    therefore treats the proposed contribution as an integrated feasibility-
    preserving design and tests the effects of feasible-DAG initialization and
    the information-guided safe repair operator by controlled ablation.
    """

    def __init__(
        self,
        scoring_method: str | BaseStructureScore | None = None,
        start_dag: DAG | None = None,
        max_indegree: int | None = None,
        expert_knowledge: ExpertKnowledge | None = None,
        return_type: str = "pdag",
        initialization: str = "feasible_dag",
        population_size: int = 100,
        crossover_prob: float = 0.5,
        mutation_prob: float = 0.2,
        gene_mutation_prob: float | None = None,
        tournament_size: int = 3,
        elite_size: int = 2,
        edge_prob: float = 0.2,
        repair_edge_selection: str = "mutual_info",
        repair_operation: str = "reverse_then_delete",
        refine: bool = False,
        epsilon: float = 1e-4,
        patience: int = 20,
        max_iter: int = 200,
        n_jobs: int = 1,
        random_state: int | None = None,
        show_progress: bool = True,
    ):
        # sklearn/pgmpy convention: constructor arguments are stored verbatim;
        # validation is deferred to fit.
        self.scoring_method = scoring_method
        self.start_dag = start_dag
        self.max_indegree = max_indegree
        self.expert_knowledge = expert_knowledge
        self.return_type = return_type
        self.initialization = initialization
        self.population_size = population_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.gene_mutation_prob = gene_mutation_prob
        self.tournament_size = tournament_size
        self.elite_size = elite_size
        self.edge_prob = edge_prob
        self.repair_edge_selection = repair_edge_selection
        self.repair_operation = repair_operation
        self.refine = refine
        self.epsilon = epsilon
        self.patience = patience
        self.max_iter = max_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.show_progress = show_progress

    # ------------------------------------------------------------------
    # The whole search
    # ------------------------------------------------------------------
    def _fit(self, X: pd.DataFrame):
        """Run one complete search on the data ``X`` and store the result.

        Every call below is one step. The method of each step follows in this
        file, in the same order.

        Working state
        -------------
        The steps share a few private attributes. Each is set once, by the
        step named here, and is only read afterwards:

        _constraints (set by ``_read_expert_knowledge``)
            The four hard constraints, as keyword arguments for initialization
            and repair.
        _repair_settings (set by ``_prepare_search``)
            The same four, plus the two repair switches.
        _edge_weights (set by ``_prepare_search``)
            Pairwise mutual information; empty when repair chooses at random.
        _new_individual (set by ``_prepare_search``)
            The DEAP class that turns a chromosome into an individual. An
            individual is a chromosome (a list of loci) with a fitness.
        _initialization_repairs, _evolution_repairs (set by ``_prepare_search``)
            Counters of what repair did in generation zero and afterwards.
        """
        # The column order of X fixes the order of the nodes, and with it the
        # meaning of every locus of a chromosome.
        self.variables_ = list(X.columns)
        self.n_features_in_ = len(self.variables_)
        self.feature_names_in_ = np.asarray(self.variables_, dtype=object)

        self._check_settings()
        self._build_score(X)
        expert = self._read_expert_knowledge(X)
        self._prepare_search(X)

        streams = make_random_streams(self.random_state)
        population = self._first_population(streams)
        self._evolve(population, streams)
        self._store_result(X, expert)
        return self

    # ------------------------------------------------------------------
    # Step: are the constructor arguments valid?
    # ------------------------------------------------------------------
    def _check_settings(self) -> None:
        """Raise ``ValueError`` when a constructor argument is not valid.

        The constructor only stores its arguments (the scikit-learn and pgmpy
        convention), so every check happens here, at the start of ``fit``.

        Each call below is one rule: the condition that must hold, and the
        message of the error when it does not hold.
        """
        _require(
            self.initialization in {"feasible_dag", "random_chromosome_repair"},
            "initialization must be 'feasible_dag' or 'random_chromosome_repair'",
        )
        _require(self.population_size >= 2, "population_size must be at least 2")
        _require(0 <= self.crossover_prob <= 1, "crossover_prob must lie in [0, 1]")
        _require(0 <= self.mutation_prob <= 1, "mutation_prob must lie in [0, 1]")
        _require(
            self.gene_mutation_prob is None or 0 <= self.gene_mutation_prob <= 1,
            "gene_mutation_prob must lie in [0, 1] or be None",
        )
        _require(self.tournament_size >= 2, "tournament_size must be at least 2")
        _require(
            0 <= self.elite_size < self.population_size,
            "elite_size must be in [0, population_size)",
        )
        _require(0 <= self.edge_prob <= 1, "edge_prob must lie in [0, 1]")
        _require(
            self.repair_edge_selection in {"mutual_info", "random"},
            "repair_edge_selection must be 'mutual_info' or 'random'",
        )
        _require(
            self.repair_operation in {"delete", "reverse_then_delete"},
            "repair_operation must be 'delete' or 'reverse_then_delete'",
        )
        _require(
            str(self.return_type).lower() in {"dag", "pdag"},
            "return_type must be one of: dag, pdag",
        )
        _require(
            self.max_indegree is None or self.max_indegree >= 0,
            "max_indegree must be non-negative or None",
        )
        _require(self.epsilon >= 0, "epsilon must be non-negative")
        _require(self.patience >= 1, "patience must be at least 1")
        _require(self.max_iter >= 1, "max_iter must be at least 1")
        _require(self.n_jobs != 0, "n_jobs cannot be 0")

    # ------------------------------------------------------------------
    # Step: the score that the search maximizes
    # ------------------------------------------------------------------
    def _build_score(self, X: pd.DataFrame) -> None:
        """Create the pgmpy score object and store it in ``score_``."""
        self.score_ = get_scoring_method(self.scoring_method, X)

        # Mutual information, as this package computes it, treats every value
        # as a category label. That is wrong for continuous measurements.
        # A pgmpy score says which kinds of data it supports, so a score for
        # continuous or mixed data is rejected here. A custom score class that
        # says nothing is the caller's responsibility.
        not_only_discrete = data_types_of(self.score_) & {"continuous", "mixed"}
        if self.repair_edge_selection == "mutual_info" and not_only_discrete:
            raise ValueError(
                "repair_edge_selection='mutual_info' is intended for discrete "
                "data. Use repair_edge_selection='random' or provide a "
                "data-type-appropriate repair heuristic for continuous/mixed data."
            )

    # ------------------------------------------------------------------
    # Step: the hard constraints
    # ------------------------------------------------------------------
    def _read_expert_knowledge(self, X: pd.DataFrame) -> ExpertKnowledge:
        """Read the hard constraints from the caller's ``ExpertKnowledge``.

        The constraints are stored in ``_constraints``. The method returns a
        private copy of the knowledge object; only the optional refinement
        needs it again.
        """
        expert = private_copy(self.expert_knowledge)
        required, forbidden, search_space = edge_sets(expert, X)
        self._constraints = {
            "required_edges": required,
            "forbidden_edges": forbidden,
            "search_space": search_space,
            "max_indegree": self.max_indegree,
        }
        # Stop here, before any sampling, when the constraints contradict
        # each other.
        Constraints(**self._constraints).check(self.variables_)
        return expert

    # ------------------------------------------------------------------
    # Step: what the generations need
    # ------------------------------------------------------------------
    def _prepare_search(self, X: pd.DataFrame) -> None:
        """Create the repair settings, the counters and the DEAP objects."""
        # --- Repair -------------------------------------------------------
        self._repair_settings = {
            **self._constraints,
            "edge_selection": self.repair_edge_selection,
            "repair_operation": self.repair_operation,
        }
        # Mutual information guides repair only. It is not the fitness.
        if self.repair_edge_selection == "mutual_info":
            self._edge_weights = pairwise_mutual_information(X)
        else:
            self._edge_weights = {}
        self._initialization_repairs = RepairStats()
        self._evolution_repairs = RepairStats()

        # --- Scores -------------------------------------------------------
        # score_cache_ maps a chromosome (as a tuple) to its score, so that a
        # structure seen before is not scored again.
        self.score_cache_: dict[tuple[int, ...], float] = {}
        self.n_score_evaluations_ = 0
        self.history_: list[GenerationRecord] = []

        # --- DEAP ---------------------------------------------------------
        self.toolbox_, self._new_individual = make_toolbox(
            tournament_size=self.tournament_size,
            gene_mutation_prob=self._locus_mutation_probability(),
        )
        self.deap_hall_of_fame_ = tools.HallOfFame(1)
        self.deap_logbook_ = tools.Logbook()
        self.deap_logbook_.header = [
            "gen",
            "best",
            "mean",
            "unique_scores",
            "unique_structures",
            "cache",
        ]

    def _locus_mutation_probability(self) -> float:
        """Return the probability that mutation redraws one locus.

        The default is ``1 / chromosome_length``: a mutated chromosome then
        has one redrawn locus on average.
        """
        if self.gene_mutation_prob is not None:
            return self.gene_mutation_prob
        chromosome_length = code_length(len(self.variables_))
        return 1.0 / max(1, chromosome_length)

    # ------------------------------------------------------------------
    # Step: generation zero
    # ------------------------------------------------------------------
    def _first_population(self, streams: RandomStreams) -> list:
        """Create, score and record generation zero.

        Every individual is feasible. When ``start_dag`` is given, it becomes
        the first individual. All others come from the chosen initializer.
        """
        population = []
        if self.start_dag is not None:
            population.append(self._start_individual(streams.initialization_repair))
        while len(population) < self.population_size:
            population.append(self._sample_individual(streams))

        self._evaluate_population(population)
        self.deap_hall_of_fame_.update(population)
        self._record_generation(0, population)
        self.initial_population_summary_ = self._population_summary(population)
        return population

    def _start_individual(self, repair_rng: random.Random):
        """Return the caller's ``start_dag`` as a feasible individual.

        The start DAG is repaired first, because nothing guarantees that it
        respects the hard constraints.
        """
        is_dag_on_the_variables = isinstance(self.start_dag, DAG) and set(
            self.start_dag.nodes()
        ) == set(self.variables_)
        if not is_dag_on_the_variables:
            raise ValueError("start_dag must be a pgmpy DAG with exactly the variables in X")

        start, stats = repair_graph(
            self.start_dag, self._edge_weights, rng=repair_rng, **self._repair_settings
        )
        self._initialization_repairs += stats
        return self._new_individual(encode_dag(start, self.variables_))

    def _sample_individual(self, streams: RandomStreams):
        """Return one new individual from the chosen initializer."""
        if self.initialization == "feasible_dag":
            # Sample a feasible DAG directly. No repair is needed.
            code = sample_feasible_code(
                self.variables_,
                edge_prob=self.edge_prob,
                rng=streams.initialization,
                **self._constraints,
            )
        else:
            # The control of the initialization experiment: sample a raw
            # chromosome, then repair it.
            code, stats = sample_raw_repaired_code(
                self.variables_,
                edge_weights=self._edge_weights,
                edge_prob=self.edge_prob,
                rng=streams.initialization,
                repair_rng=streams.initialization_repair,
                **self._repair_settings,
            )
            self._initialization_repairs += stats
        return self._new_individual(code)

    # ------------------------------------------------------------------
    # Scoring (used by generation zero and by every later generation)
    # ------------------------------------------------------------------
    def _evaluate_population(self, population: list) -> None:
        """Give a score to every individual that does not have one.

        An individual has no valid score when it is new, or when crossover or
        mutation has touched it. A chromosome that was scored before gets its
        score from the cache.
        """
        # 1. The individuals that need a score.
        pending = [individual for individual in population if not individual.fitness.valid]

        # 2. Their chromosomes that were never scored, each one once.
        #    ``dict.fromkeys`` removes repeats and keeps the order.
        codes = dict.fromkeys(tuple(individual) for individual in pending)
        new_codes = [code for code in codes if code not in self.score_cache_]

        # 3. Score them and remember the scores.
        for code, score in zip(new_codes, self._score_all(new_codes), strict=True):
            self.score_cache_[code] = float(score)
        self.n_score_evaluations_ += len(new_codes)

        # 4. Every pending individual takes its score from the cache.
        for individual in pending:
            individual.fitness.values = (self.score_cache_[tuple(individual)],)

    def _score_all(self, codes: list[tuple[int, ...]]) -> list[float]:
        """Score several chromosomes, in threads when ``n_jobs`` is not 1."""
        if self.n_jobs == 1:
            return [self._score(code) for code in codes]
        # Threads avoid copying the pgmpy score object and the data.
        return Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(self._score)(code) for code in codes
        )

    def _score(self, code: tuple[int, ...]) -> float:
        """Score one chromosome with the pgmpy score object."""
        graph = to_pgmpy_dag(decode_code(code, self.variables_))
        return float(self.score_.score(graph))

    # ------------------------------------------------------------------
    # Step: the later generations
    # ------------------------------------------------------------------
    def _evolve(self, population: list, streams: RandomStreams) -> None:
        """Produce generation after generation until a stopping rule applies.

        The search stops after ``max_iter`` generations, or earlier, when
        ``patience`` generations in a row brought no improvement larger than
        ``epsilon``. The best individual of all generations is kept in
        ``deap_hall_of_fame_``, so this method returns nothing.
        """
        # best_seen: the best score at the last improvement larger than epsilon.
        # stagnant:  the number of generations since that improvement.
        best_seen = self._best_score_so_far()
        stagnant = 0

        # DEAP's operators draw from Python's global random generator. It is
        # seeded for this loop only, and the caller's state is restored after.
        with isolated_global_random(streams.deap_random_seed):
            for generation in self._generation_numbers():
                population = self._next_generation(population, streams.repair)
                self.deap_hall_of_fame_.update(population)
                self._record_generation(generation, population)

                best_now = self._best_score_so_far()
                if best_now - best_seen > self.epsilon:
                    best_seen = best_now
                    stagnant = 0
                else:
                    stagnant += 1
                if stagnant >= self.patience:
                    break

    def _generation_numbers(self):
        """Return the numbers 1 to ``max_iter``, with a progress bar when asked."""
        if self.show_progress and config.SHOW_PROGRESS:
            return trange(1, int(self.max_iter) + 1, desc="GeneticSearch")
        return range(1, int(self.max_iter) + 1)

    def _best_score_so_far(self) -> float:
        """Return the score of the best individual of all generations so far."""
        return float(self.deap_hall_of_fame_[0].fitness.values[0])

    # ------------------------------------------------------------------
    # One generation
    # ------------------------------------------------------------------
    def _next_generation(self, population: list, repair_rng: random.Random) -> list:
        """Return the next population, built from ``population``.

        Steps
        -----
        1. Copy the ``elite_size`` best individuals unchanged.
        2. Select the parents of the other individuals by tournament and copy
           them. The copies are the offspring.
        3. Crossover, 4. mutation, 5. repair, 6. scoring of the offspring.

        Steps 2, 3 and 4 draw from Python's global generator, which ``_evolve``
        has seeded. Step 5 draws from ``repair_rng``. Because the two streams
        are separate, a repair rule that draws random numbers cannot shift the
        draws of selection, crossover and mutation.
        """
        elites = [self.toolbox_.clone(best) for best in tools.selBest(population, self.elite_size)]
        parents = self.toolbox_.select(population, k=self.population_size - self.elite_size)
        offspring = [self.toolbox_.clone(parent) for parent in parents]

        self._crossover(offspring)
        self._mutate(offspring)
        self._repair_changed(offspring, repair_rng)
        self._evaluate_population(offspring)
        return elites + offspring

    def _crossover(self, offspring: list) -> None:
        """Step 3: cross over neighboring pairs of offspring.

        With probability ``crossover_prob``, the two offspring of a pair
        exchange the loci between two cut points (DEAP's ``cxTwoPoint``).
        Deleting the fitness values marks an individual as changed.
        """
        for left, right in zip(offspring[::2], offspring[1::2]):
            # ``cxTwoPoint`` needs at least two loci. A network with fewer than
            # three variables has fewer; then there is no crossover.
            if len(left) >= 2 and random.random() < self.crossover_prob:
                self.toolbox_.mate(left, right)
                del left.fitness.values
                del right.fitness.values

    def _mutate(self, offspring: list) -> None:
        """Step 4: mutate offspring.

        With probability ``mutation_prob``, an offspring is mutated: each of
        its loci is redrawn from {0, 1, 2} with the probability of
        ``_locus_mutation_probability`` (DEAP's ``mutUniformInt``). A redraw
        can give the old value back, so a mutated offspring is not always a
        different chromosome.
        """
        for individual in offspring:
            if random.random() < self.mutation_prob:
                self.toolbox_.mutate(individual)
                del individual.fitness.values

    def _repair_changed(self, offspring: list, repair_rng: random.Random) -> None:
        """Step 5: repair every offspring that crossover or mutation changed.

        Crossover and mutation know nothing about graphs. Their result can
        have a directed cycle or break a hard constraint. Repair makes it
        feasible again, so no infeasible graph is ever scored.
        """
        for individual in offspring:
            if individual.fitness.valid:
                # Not changed: still a copy of a feasible parent.
                continue
            repaired, stats = repair_code(
                list(individual),
                self.variables_,
                self._edge_weights,
                rng=repair_rng,
                **self._repair_settings,
            )
            individual[:] = repaired
            self._evolution_repairs += stats

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def _record_generation(self, generation: int, population: list) -> None:
        """Append one :class:`GenerationRecord` to ``history_`` and to the logbook."""
        scores = [float(individual.fitness.values[0]) for individual in population]
        record = GenerationRecord(
            generation=generation,
            best_score=max(scores),
            mean_score=fmean(scores),
            unique_scores=len(set(scores)),
            unique_structures=len({tuple(individual) for individual in population}),
            cache_size=len(self.score_cache_),
        )
        self.history_.append(record)
        self.deap_logbook_.record(
            gen=generation,
            best=record.best_score,
            mean=record.mean_score,
            unique_scores=record.unique_scores,
            unique_structures=record.unique_structures,
            cache=record.cache_size,
        )

    def _population_summary(self, population: list) -> dict[str, float | int]:
        """Summarize generation zero for the initialization experiment."""
        scores = [float(individual.fitness.values[0]) for individual in population]
        # A locus that is not 0 is one edge.
        edge_counts = [sum(1 for locus in individual if locus != 0) for individual in population]
        return {
            "best_score": max(scores),
            "mean_score": fmean(scores),
            "mean_edges": fmean(edge_counts),
            "min_edges": min(edge_counts),
            "max_edges": max(edge_counts),
            "unique_structures": len({tuple(individual) for individual in population}),
        }

    # ------------------------------------------------------------------
    # Step: the fitted attributes
    # ------------------------------------------------------------------
    def _store_result(self, X: pd.DataFrame, expert: ExpertKnowledge) -> None:
        """Turn the best individual into the fitted attributes."""
        best = self.deap_hall_of_fame_[0]
        self.ga_score_ = float(best.fitness.values[0])
        best_graph = decode_code(list(best), self.variables_)
        if self.refine:
            best_graph = self._refine(best_graph, X, expert)

        # The fitted DAG has its nodes in the column order of X. This makes
        # the results of two runs directly comparable.
        self.dag_ = to_pgmpy_dag(best_graph, nodes=self.variables_)
        self.best_score_ = float(self.score_.score(self.dag_))
        self.n_iter_ = self.history_[-1].generation

        if self.return_type.lower() == "dag":
            self.causal_graph_ = self.dag_
        else:
            self.causal_graph_ = self.dag_.to_pdag()
        self.adjacency_matrix_ = adjacency_matrix(self.causal_graph_, self.variables_)

        # The repair counters, published as plain dictionaries.
        total = RepairStats()
        total += self._initialization_repairs
        total += self._evolution_repairs
        self.repair_stats_ = asdict(total)
        self.initialization_repair_stats_ = asdict(self._initialization_repairs)
        self.evolution_repair_stats_ = asdict(self._evolution_repairs)

    def _refine(self, best_graph, X: pd.DataFrame, expert: ExpertKnowledge):
        """Improve the best DAG by pgmpy's hill climbing, under the same constraints.

        This is the historical hybrid of genetic search and local search. It
        is an optional feature and is switched off in the experiments of the
        paper.
        """
        hill_climb = HillClimbSearch(
            scoring_method=self.score_,
            start_dag=to_pgmpy_dag(best_graph),
            max_indegree=self.max_indegree,
            expert_knowledge=expert,
            return_type="dag",
            show_progress=False,
        )
        return hill_climb.fit(X).causal_graph_
