"""Historical mapping from the author's 2022 research code to this package.

The 2022 code is the last revision of bn-dbn-sl (Python, 2018-2019, revisited
in 2022). The ternary encoding and the mutual-information-guided cycle repair
are older: both first appear in the Java prototype bn-structure-learning-java
(2016-2017).

This file is documentation only; it is not imported by the package. The modern
implementation deliberately retains DEAP as the generic evolutionary engine.
The important modernization is therefore not replacement of DEAP, but a clean
division of responsibility: DEAP handles generic evolutionary operators while
Bayesian-network-specific feasibility, repair, constraints, and pgmpy scoring
remain in this project.
"""

# Historical -> current conceptual mapping:
#
#   DEAP tools.selTournament  -> _deap.make_toolbox(...).select
#   DEAP tools.cxTwoPoint     -> _deap.make_toolbox(...).mate
#   DEAP mutUniformInt        -> _deap.make_toolbox(...).mutate
#   DEAP HallOfFame/Logbook   -> GeneticSearch fitted diagnostics
#   ternary encoding          -> _encoding.py
#   MI-guided cycle repair    -> _repair.py (cycle-localized and cycle-safe)
#   random valid DAG idea     -> _initialization.py (constraint-aware form)
