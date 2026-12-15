Feasibility-Preserving Evolutionary Search for Bayesian Network Structure Learning - source of the presentation (HTML)

This folder holds the source of the presentation and the script that builds it. The finished presentation is in ../bn-genetic-search-slides/; reading it needs nothing from this folder. The design follows the presentation at https://miraflor.github.io/msar-sl/: the same colours, fonts, logos, header and slide mechanics.

Files
  bn-genetic-search-deck.src.html   the source: the presentation with its equations still written in LaTeX
  build.js                          renders the equations with KaTeX and writes the finished presentation
  check_figures.js                  checks the algorithms that the figures use, straight from the source
  package.json, package-lock.json   the exact versions of KaTeX and of the three text fonts that build.js uses

To change the presentation
  1. Install Node.js (tested with version 22). Then, in this folder, run:
       npm ci
  2. Edit bn-genetic-search-deck.src.html. Inline equations are written between \( and \), displayed equations between \[ and \].
  3. In this folder, run:
       node build.js
     It writes ../bn-genetic-search-slides/bn-genetic-search-deck.html, and next to it katex.css, fonts.css and the fonts in fonts/. It does not touch the logos or the two favicon files in that folder.
  4. If a figure or its algorithm changed, run:
       node check_figures.js
  5. Commit the changes. Then publish them: on GitHub, open Actions, choose "Publish BN Genetic Search paper and slides" and run the workflow (.github/workflows/pages.yml). The workflow copies bn-genetic-search-deck.html to index.html.

How the source is laid out
  The source is one file, in this order.
  <style>            the shared design system, taken from the msar-sl presentation: colours, fonts, header, panels, cards, tables, the scrolly layout, the glossary
  <style id="deckCss">  the rules added for this presentation; the colours of the edges of a graph are listed there under "graphs drawn as SVG"
  <header>, <aside>  the header controls, and the panel "Terms" with the glossary and the references
  <main>             the slides. One slide is one <div class="panel">, or one <div class="step"> inside a <div class="scrolly">. Each slide ends with a line that names the section of the paper it comes from
  <template>         the text that an equation opens when it is selected. The equation carries data-sheet="NAME"; its text is the template with id="sh-NAME". There are two: sh-bdeu, a sketch of the derivation of the BDeu score, and sh-bic, the same for BIC
  <script>           part 1: the page (counter, progress bar, outline, the line "Previously"); part 2: the algorithms of the paper; part 3: the figures, one block per figure; part 4: scrolling

Things to keep in mind
  - A slide must fit in one window, also in a browser zoomed to 125%. The source was checked at 1229 x 590 pixels, which is a laptop window at that zoom, and at 1229 x 691 pixels: a 1920 x 1080 screen with 125% display scaling and 125% browser zoom.
  - The cards of the BDeu and BIC slides (class "bicg") are size containers. In a narrow card the title and the rows (fit, penalty, score) get smaller, so that the numbers keep a margin of about 9 pixels from the border. Without this, at 1229 x 691 pixels the numbers of the BIC slide touched the borders of their cards.
  - In the script, do not write a backslash followed by an opening parenthesis or an opening square bracket: build.js reads both as the start of an equation.
  - The slide numbers in the outline are worked out by the script from the ids of the slides (data-first and data-last), so they stay right when a slide is added or removed.
  - The figures are illustrations that run in the page. In most of them the mutual-information values and random numbers are made up, and the slides say so. The slide of the loop of the paper (block FE) and the title slide (block FH) compute their mutual information from the sampled table, as the package does. No figure shows results of the benchmark.
  - The title slide and the slides on the BDeu score, on BIC and on the two genetic algorithms compute their numbers in the page, from 500 rows that the page samples from the network A -> B -> D <- C (function sampleData). The seeds are fixed in the blocks FH, FB, FQ, FE and FG of the script, so every reader sees the same numbers. These slides all use the same 500 rows.
  - The BIC slide prints its numbers with two decimals. With one decimal, the printed fit minus the printed penalty of the last graph would differ from its printed score by 0.1.
  - The slide with the derivation of the BDeu score is written as two columns of numbered lines (class "bb2"): one short line of text, then one equation. A box under them repeats the meaning of the symbols.
  - The title slide shows a genetic search across networks (block FH): each column is one generation of 5 networks, lines join each network to its parents, and at the end the line of ancestors of the best network turns orange. It runs the loop of the paper (evoGeneration) on the same 500 rows as the score slides, with settings chosen for a lively sketch rather than those of the package: 5 networks, 1 copy of the best, crossover always, mutation probability 0.5, edge probability 0.3. It cycles through the seeds 385, 572 and 327, which reach the class of the true graph within 9 generations; section 11 of check_figures.js checks them. With reduced motion, the slide shows the end of the first run, still.
  - The title slide names the course: DS 397 Probabilistic Graphical Models, submitted to Prof. Adrian Roy Valdez.
  - The second slide gives the history of the idea. Its dates and descriptions follow the README files and the code of the two earlier repositories that it links to. A card in its right column (class "pkg") presents this repository as the reusable package that grew out of them; its facts follow pyproject.toml and the test workflow.
  - The lines labelled "source" on the slides of the chromosome, of crossover and of repair name the earliest uses that were found in the literature. The full references are in the panel "Terms".
  - The genetic algorithm on its slide is a small version of the one in Larranaga et al. (1996): 6 graphs, one child per round, no copies, no local optimizer. The slide says so.
  - The slide before it runs the loop of the paper (Section 3.4; block FE, functions evoInit and evoGeneration) with the settings of the package, except a population of 6 in place of 100: 2 copies of the best, tournaments of 3, crossover probability 0.5, mutation probability 0.2 with each cell redrawn with probability 1/6, repair by mutual information with reverse-then-delete, BDeu with equivalent sample size 10. Generation 0 comes from the feasible initializer with edge probability 0.2. Seed 228047 was chosen because its generation 1 shows every step (two crossovers, a mutation and a repair) and its best graph becomes the true graph in generation 8; section 10 of check_figures.js checks this run. The figure stops there; the package stops after a number of generations without improvement.
  - Play on that slide shows generation 1 step by step and the later generations whole. Next step always shows the next step. A card that moves is a copy of the card drawn over the page for 0.6 seconds (class "evfly"); with reduced motion nothing moves and nothing starts by itself.
  - The figure of that slide (class "evo") is a size container: below 480 pixels of width, as on a phone, its three columns stand one above the other. In a window from 900 to 1100 pixels wide, the slide gives more room to its text, and below 1200 pixels the text under the figure keeps room for 3 lines, so that the buttons do not move.
  - The deck ends with the slide on the metric. The author line, the logos, and the links to the paper, the source code and the notebook in Colab are under its figure (class "endrow").
