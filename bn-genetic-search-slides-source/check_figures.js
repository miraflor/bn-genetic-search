// Checks the algorithms that the figures of the presentation use. It reads them from the source of the presentation,
// so it tests exactly the code that runs in the page.
//
// Usage, in this folder:   node check_figures.js
//
// What it checks:
//   1. the worked example of the repair slides: reverse B > C, delete D > E, reverse E > C; edges on a cycle 8, 5, 4, 0
//   2. the crossover example: both parents acyclic; some cut points give a cyclic child, others an acyclic one
//   3. the conversion of a DAG to its CPDAG, on graphs whose CPDAG is known
//   4. the feasible initializer: 3,000 draws, every one feasible
//   5. cycle repair under the four rules: 16,000 runs; it always ends in an acyclic graph, the number of edges on a
//      cycle falls at every iteration, and the iterations never exceed the number of edges (Theorem 1 of the paper)
//   6. repair with required and forbidden edges: 3,000 runs; the restrictions hold in every result
//   7. the scores of the BDeu slide: the BDeu formula against a second way of computing the same probability (row by
//      row); equal scores for equivalent DAGs; a fit that never falls when an edge is added; the numbers on the slide
//   8. the scores of the BIC slide: the number of free parameters of known graphs; the fit against a second way of
//      computing it (row by row); the score as the fit minus the penalty; equal scores for equivalent DAGs; the numbers
//      on the slide, and that the fit minus the penalty gives the score in every cell as printed
//   9. the genetic algorithm of the slide after them: the first round as the slide describes it, the round in which the
//      best graph enters the true equivalence class, and 12,000 rounds from other seeds in which every child is acyclic
const fs = require("fs"), path = require("path");
const src = fs.readFileSync(path.join(__dirname, "bn-genetic-search-deck.src.html"), "utf8");
const a = src.indexOf("PART 2 OF THE SCRIPT"), b = src.indexOf("PART 3 OF THE SCRIPT");
if (a < 0 || b < 0) { console.log("The two markers PART 2 OF THE SCRIPT and PART 3 OF THE SCRIPT were not found in the source."); process.exit(1); }
const code = src.slice(src.indexOf("*/", a) + 2, src.lastIndexOf("/*", b));
const A = (new Function(code + ";return {rng,hasE,reach,pathST,findCycle,cyclic,pairs,decode,encode,cross2,repairStep,repairAll,feasibleInit,rawInit,fakeMI,cpdag,stateDist,indeg,lgam,sampleData,parentsOf,famCounts,scoreGraph,dimGraph,bicGraph,bitsToEdges,gaRepair,gaInit,gaRound};"))();
const { rng, hasE, findCycle, cyclic, decode, encode, cross2, repairStep, repairAll, feasibleInit, rawInit, fakeMI, cpdag, stateDist, indeg,
        lgam, sampleData, parentsOf, scoreGraph, dimGraph, bicGraph, bitsToEdges, gaInit, gaRound } = A;
let fails = 0; const ok = (c, m) => { console.log((c ? "  ok    " : "  FAIL  ") + m); if (!c) fails++; };
const L = "ABCDEFGHIJ", es = E => E.map(e => L[e[0]] + ">" + L[e[1]]).join(" ");

console.log("1. the worked example of the repair slides");
{ const n = 6, E = [[0,1],[1,2],[2,0],[2,3],[3,4],[4,2],[3,5],[5,4]], mi = [];
  for (let i = 0; i < n; i++) mi.push(new Array(n).fill(0));
  const set = (x, y, v) => { mi[x][y] = mi[y][x] = v; };
  set(0,1,.04); set(1,2,.08); set(2,0,.22); set(2,3,.27); set(3,4,.05); set(4,2,.19); set(3,5,.24); set(5,4,.21);
  let G = E, counts = [cyclic(n, G).length], acts = [], r;
  while ((r = repairStep(n, G, { rule: "mi", op: "reverse", mi, req: [[0,1]] }))) { acts.push(r.act + " " + L[r.pick[0]] + ">" + L[r.pick[1]]); G = r.E2; counts.push(cyclic(n, G).length); }
  ok(acts.join(", ") === "reverse B>C, delete D>E, reverse E>C", "the three steps: " + acts.join(", "));
  ok(counts.join(" ") === "8 5 4 0", "edges on a cycle: " + counts.join(", "));
  ok(!findCycle(n, G), "the result is acyclic: " + es(G)); }

console.log("2. the crossover example");
{ const n = 4, P1 = [1,1,0,0,1,0], P2 = [2,0,2,2,0,2], cuts = [[2,4],[3,5],[1,3],[0,2],[2,6]];
  ok(!findCycle(n, decode(P1, n)) && !findCycle(n, decode(P2, n)), "both parents are acyclic");
  const res = cuts.map(c => findCycle(n, decode(cross2(P1, P2, c[0], c[1]), n)) ? "cyclic" : "acyclic");
  ok(res.join(" ") === "cyclic acyclic cyclic acyclic acyclic", "the children for the five pairs of cut points: " + res.join(", "));
  ok(JSON.stringify(encode(decode(P1, n), n)) === JSON.stringify(P1), "decoding and encoding a chromosome gives it back"); }

console.log("3. from a DAG to its CPDAG (per pair: 0 none, 1 first to second, 2 second to first, 3 undirected)");
{ const t = (n, E, exp, m) => ok(cpdag(n, E).join("") === exp, m + ": " + cpdag(n, E).join(""));
  t(3, [[0,1],[1,2]], "303", "a chain has no fixed direction");
  t(3, [[0,2],[1,2]], "011", "two arrows that meet are fixed");
  t(4, [[0,1],[1,3],[2,3]], "300011", "the true graph of the metric slide");
  t(4, [[1,0],[1,3],[2,3]], "300011", "its equivalent DAG has the same CPDAG");
  t(4, [[0,2],[1,2],[2,3]], "010101", "an arrow that follows from two meeting arrows");
  t(4, [[0,1],[0,2],[1,3],[2,3],[0,3]], "331011", "the third propagation rule");
  t(4, [[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]], "333333", "a complete DAG has no fixed direction"); }

console.log("4. the feasible initializer");
{ let bad = 0; const N = 3000;
  for (let s = 1; s <= N; s++) { const req = [[1,4],[0,2]], forb = [[3,5]], f = feasibleInit(6, req, forb, 2, .45, rng(s)), pos = [];
    f.order.forEach((v, i) => pos[v] = i);
    let good = f.E.every(e => pos[e[0]] < pos[e[1]]) && req.every(e => hasE(f.E, e[0], e[1])) && !forb.some(e => hasE(f.E, e[0], e[1])) && !findCycle(6, f.E);
    for (let v = 0; v < 6; v++) if (indeg(f.E, v) > 2) good = false;
    if (!good) bad++; }
  ok(bad === 0, N + " draws, " + bad + " not feasible"); }

console.log("5. cycle repair under the four rules");
{ const N = 4000; let viol = 0, most = 0;
  for (const rule of ["mi", "random"]) for (const op of ["delete", "reverse"])
    for (let s = 1; s <= N; s++) { const r = rng(s * 7 + 1), n = 6 + Math.floor(r() * 5), E0 = rawInit(n, .2 + .5 * r(), r), o = { rule, op, mi: fakeMI(n, r), rand: rng(s + 99) };
      let G = E0, c = cyclic(n, G).length, it = 0, res;
      while ((res = repairStep(n, G, o))) { G = res.E2; it++; const c2 = cyclic(n, G).length; if (c2 >= c) viol++; c = c2; if (it > E0.length) { viol++; break; } }
      if (findCycle(n, G)) viol++; most = Math.max(most, it); }
  ok(viol === 0, (4 * N) + " runs, " + viol + " violations; the most iterations in one run: " + most); }

console.log("6. repair with required and forbidden edges");
{ let viol = 0; const N = 3000;
  for (let s = 1; s <= N; s++) { const r = rng(s * 13 + 5), n = 7, req = feasibleInit(n, [], [], 0, .25, r).E.slice(0, 3);
    let E0 = rawInit(n, .5, r).filter(e => !hasE(req, e[1], e[0]) && !hasE(req, e[0], e[1])).concat(req);
    const forb = [[0,1],[2,3]].filter(e => !hasE(req, e[0], e[1])); E0 = E0.filter(e => !hasE(forb, e[0], e[1]));
    const R = repairAll(n, E0, { rule: "mi", op: "reverse", mi: fakeMI(n, r), req, forb, dmax: 0 });
    if (findCycle(n, R.E) || !req.every(e => hasE(R.E, e[0], e[1])) || forb.some(e => hasE(R.E, e[0], e[1])) || R.log.length > E0.length) viol++; }
  ok(viol === 0, N + " runs, " + viol + " violations"); }

console.log("7. the scores of the BDeu slide");
{ const n = 4, ALPHA = 10, D = sampleData(500, rng(4001)), TRUE = [[0,1],[1,3],[2,3]];
  ok(Math.abs(lgam(1)) < 1e-12 && Math.abs(lgam(5) - Math.log(24)) < 1e-12 && Math.abs(lgam(.5) - .5 * Math.log(Math.PI)) < 1e-12, "log-gamma: log Γ(1) = 0, log Γ(5) = log 24, log Γ(1/2) = log √π");
  // a second way to the same number: the probability of the table, one row after the other. The probability that the
  // next row has X_i in state k, given the rows before it, is (alpha_ijk + rows so far with j and k) / (alpha_ij + rows so far with j).
  const rowByRow = E => { const pa = parentsOf(n, E); let s = 0;
    for (let i = 0; i < n; i++) { const q = 1 << pa[i].length, a = ALPHA / (2 * q), cnt = []; for (let j = 0; j < q; j++) cnt.push([0, 0]);
      for (const row of D) { let j = 0; for (const p of pa[i]) j = j * 2 + row[p]; const k = row[i];
        s += Math.log((a + cnt[j][k]) / (2 * a + cnt[j][0] + cnt[j][1])); cnt[j][k]++; } }
    return s; };
  let worst = 0, tried = 0;
  for (let sd = 1; sd <= 200; sd++) { const E = feasibleInit(n, [], [], 0, .5, rng(sd)).E; worst = Math.max(worst, Math.abs(scoreGraph(D, n, E, "bdeu", ALPHA) - rowByRow(E))); tried++; }
  ok(worst < 1e-7, "the BDeu formula and the row-by-row probability agree on " + tried + " random DAGs (largest difference " + worst.toExponential(1) + ")");
  // equivalent DAGs: an edge x -> y may be turned around when y has the parents of x, and x itself, and no others
  let pairsTried = 0, worstEq = 0;
  for (let sd = 1; sd <= 600; sd++) { const E = feasibleInit(n, [], [], 0, .6, rng(1000 + sd)).E, pa = parentsOf(n, E);
    for (const e of E) { const x = e[0], y = e[1], want = pa[x].concat([x]).sort().join(","); if (pa[y].join(",") !== want) continue;
      const E2 = E.filter(f => f !== e).concat([[y, x]]); if (findCycle(n, E2)) continue;
      worstEq = Math.max(worstEq, Math.abs(scoreGraph(D, n, E, "bdeu", ALPHA) - scoreGraph(D, n, E2, "bdeu", ALPHA))); pairsTried++; } }
  ok(pairsTried > 100 && worstEq < 1e-7, pairsTried + " pairs of equivalent DAGs: the two BDeu scores are equal (largest difference " + worstEq.toExponential(1) + ")");
  let drops = 0, adds = 0;
  for (let sd = 1; sd <= 300; sd++) { const E = feasibleInit(n, [], [], 0, .4, rng(3000 + sd)).E, f = scoreGraph(D, n, E, "fit");
    for (let u = 0; u < n; u++) for (let v = 0; v < n; v++) { if (u === v || hasE(E, u, v) || hasE(E, v, u)) continue; const E2 = E.concat([[u, v]]); if (findCycle(n, E2)) continue;
      adds++; if (scoreGraph(D, n, E2, "fit") < f - 1e-9) drops++; } }
  ok(drops === 0, adds + " added edges: the fit never falls");
  const f0 = scoreGraph(D, n, [], "fit"), b0 = scoreGraph(D, n, [], "bdeu", ALPHA);
  const G = [[[0,1],[1,3]], TRUE, [[1,0],[1,3],[2,3]], [[0,1],[1,3],[2,3],[0,3]]];
  const fit = G.map(E => (scoreGraph(D, n, E, "fit") - f0).toFixed(1)), sc = G.map(E => (scoreGraph(D, n, E, "bdeu", ALPHA) - b0).toFixed(1));
  ok(fit.join(" ") === "131.5 171.3 171.3 172.5" && sc.join(" ") === "125.1 160.0 160.0 154.1", "the four candidates of the slide: fit " + fit.join(", ") + "; BDeu " + sc.join(", ")); }

console.log("8. the scores of the BIC slide");
{ const n = 4, D = sampleData(500, rng(4001)), half = Math.log(D.length) / 2, TRUE = [[0,1],[1,3],[2,3]];
  const MISSING = [[0,1],[1,3]], EXTRA = TRUE.concat([[0,3]]), ALL = [[0,1],[0,2],[1,2],[0,3],[1,3],[2,3]];
  // free parameters: every variable has 2 states, so a variable with p parents has (2 - 1) * 2^p of them
  const dims = [[], MISSING, TRUE, EXTRA, ALL].map(E => dimGraph(n, E));
  ok(dims.join(" ") === "4 6 8 12 15", "free parameters of the empty graph and of the four candidates: " + dims.join(", "));
  // a second way to the fit: the log-probability of the table, one row after the other, with every probability set to
  // its best value, (rows with j and k) / (rows with j)
  const fitByRows = E => { const pa = parentsOf(n, E); let s = 0;
    for (let i = 0; i < n; i++) { const q = 1 << pa[i].length, cnt = []; for (let j = 0; j < q; j++) cnt.push([0, 0]);
      const cfg = row => { let j = 0; for (const p of pa[i]) j = j * 2 + row[p]; return j; };
      for (const row of D) cnt[cfg(row)][row[i]]++;
      for (const row of D) { const c = cnt[cfg(row)]; s += Math.log(c[row[i]] / (c[0] + c[1])); } }
    return s; };
  let worstFit = 0, worstBic = 0, tried = 0;
  for (let sd = 1; sd <= 200; sd++) { const E = feasibleInit(n, [], [], 0, .5, rng(7000 + sd)).E, f = fitByRows(E);
    worstFit = Math.max(worstFit, Math.abs(scoreGraph(D, n, E, "fit") - f));
    worstBic = Math.max(worstBic, Math.abs(bicGraph(D, n, E) - (f - half * dimGraph(n, E)))); tried++; }
  ok(worstFit < 1e-7, "the fit and the row-by-row log-likelihood agree on " + tried + " random DAGs (largest difference " + worstFit.toExponential(1) + ")");
  ok(worstBic < 1e-7, "BIC = fit - (log N)/2 x free parameters on the same DAGs (largest difference " + worstBic.toExponential(1) + ")");
  // equivalent DAGs: an edge x -> y may be turned around when y has the parents of x, and x itself, and no others
  let pairsTried = 0, worstEq = 0, dimDiff = 0;
  for (let sd = 1; sd <= 600; sd++) { const E = feasibleInit(n, [], [], 0, .6, rng(1000 + sd)).E, pa = parentsOf(n, E);
    for (const e of E) { const x = e[0], y = e[1], want = pa[x].concat([x]).sort().join(","); if (pa[y].join(",") !== want) continue;
      const E2 = E.filter(f => f !== e).concat([[y, x]]); if (findCycle(n, E2)) continue;
      worstEq = Math.max(worstEq, Math.abs(bicGraph(D, n, E) - bicGraph(D, n, E2))); if (dimGraph(n, E) !== dimGraph(n, E2)) dimDiff++; pairsTried++; } }
  ok(pairsTried > 100 && worstEq < 1e-7 && dimDiff === 0, pairsTried + " pairs of equivalent DAGs: the two BIC scores are equal (largest difference " + worstEq.toExponential(1) + "), and so are the numbers of free parameters");
  // the numbers on the slide: differences from the graph with no edges, printed with two decimals
  const f0 = scoreGraph(D, n, [], "fit"), d0 = dimGraph(n, []), b0 = bicGraph(D, n, []), G = [MISSING, TRUE, EXTRA, ALL];
  const fit = G.map(E => (scoreGraph(D, n, E, "fit") - f0).toFixed(2)), pen = G.map(E => (half * (dimGraph(n, E) - d0)).toFixed(2)), sc = G.map(E => (bicGraph(D, n, E) - b0).toFixed(2));
  ok(fit.join(" ") === "131.53 171.31 172.49 173.15" && pen.join(" ") === "6.21 12.43 24.86 34.18" && sc.join(" ") === "125.32 158.88 147.63 138.97",
     "the four candidates of the slide: fit " + fit.join(", ") + "; penalty " + pen.join(", ") + "; BIC " + sc.join(", "));
  ok(G.every((E, i) => (fit[i] - pen[i]).toFixed(2) === sc[i]), "in every cell, the printed fit minus the printed penalty is the printed score");
  ok(sc.indexOf(String(Math.max.apply(null, sc.map(Number)).toFixed(2))) === 1, "the true graph has the highest BIC of the four");
  ok((sc[1] - sc[3]).toFixed(2) === "19.91", "the score of the graph with all pairs joined is lower than that of the true graph by " + (sc[1] - sc[3]).toFixed(2));
  ok(half.toFixed(2) === "3.11" && (Math.log(2000) / 2).toFixed(2) === "3.80" && (Math.log(10000) / 2).toFixed(2) === "4.61", "(log N)/2 for 500, 2,000 and 10,000 rows: 3.11, 3.80, 4.61"); }

console.log("9. the genetic algorithm of Larranaga et al., as the slide runs it");
{ const n = 4, D = sampleData(500, rng(4001)), TC = cpdag(n, [[0,1],[1,3],[2,3]]).join("");
  const r = rng(9017); let pop = gaInit(6, n, D, r), first = null, hit = -1, bad = 0, lower = 0;
  ok(pop.every((x, k) => k === 0 || pop[k - 1].s >= x.s) && pop.every(x => !findCycle(n, bitsToEdges(x.b, n))), "the first population: 6 acyclic graphs, the best first");
  for (let t = 1; t <= 40; t++) { const o = gaRound(pop, n, D, .1, r); if (t === 1) first = o;
    if (findCycle(n, bitsToEdges(o.child, n))) bad++; if (o.next[0].s < pop[0].s) lower++;
    pop = o.next; if (hit < 0 && cpdag(n, bitsToEdges(pop[0].b, n)).join("") === TC) hit = t; }
  ok(first.a === 0 && first.b === 1 && first.cut === 14 && first.mut.length === 2 && !!first.cycle && first.fixed.length === 3 && first.kept && first.next.map(x => x.b).indexOf(first.child) === 2,
     "round 1: ranks 1 and 2, cut after 14 bits, 2 bits flipped, a cycle, 3 edges removed, the child enters at rank 3");
  ok(hit === 13, "the best graph enters the true equivalence class in round " + hit);
  ok(bad === 0 && lower === 0, "40 rounds: every child is acyclic after repair, and the best score never falls");
  let viol = 0, rounds = 0;
  for (let sd = 1; sd <= 300; sd++) { const rr = rng(50000 + sd); let P = gaInit(6, n, D, rr);
    for (let t = 1; t <= 40; t++) { const o = gaRound(P, n, D, .1, rr); rounds++;
      if (findCycle(n, bitsToEdges(o.child, n)) || o.next[0].s < P[0].s || o.next.length !== 6 || o.a === o.b) viol++;
      if (o.kept && P.some(x => x.b.join("") === o.child.join(""))) viol++;
      for (let k = 1; k < 6; k++) if (o.next[k - 1].s < o.next[k].s) viol++;
      P = o.next; } }
  ok(viol === 0, rounds + " rounds from 300 other seeds: " + viol + " violations (a cyclic child, a best score that falls, a copy that enters, a population out of order)"); }

console.log(fails ? "\n" + fails + " check(s) failed" : "\nall checks passed");
process.exit(fails ? 1 : 0);
