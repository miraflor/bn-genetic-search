// Builds the presentation. It pre-renders the mathematics in the source with KaTeX, so the
// published page needs no script at run time -- only katex.css and the woff2 fonts.
// Markers in the source:  \[ ... \]  display     \( ... \)  inline
//
// Usage, in this folder, after "npm ci":   node build.js [SOURCE] [OUTPUT]
//   SOURCE  default: bn-genetic-search-deck.src.html in this folder
//   OUTPUT  default: ../bn-genetic-search-slides/bn-genetic-search-deck.html
// Next to OUTPUT it writes katex.css, fonts.css and fonts/ (the KaTeX fonts and the three text fonts).
// The logos in the output folder are not touched.
const fs = require("fs");
const path = require("path");
const katex = require("katex");

const SRC = path.resolve(process.argv[2] || path.join(__dirname, "bn-genetic-search-deck.src.html"));
const OUT = path.resolve(process.argv[3] || path.join(__dirname, "..", "bn-genetic-search-slides", "bn-genetic-search-deck.html"));
fs.mkdirSync(path.join(path.dirname(OUT), "fonts"), { recursive: true });

let s = fs.readFileSync(SRC, "utf8");
let nD = 0, nI = 0, bad = [];

function render(tex, display) {
  try {
    return katex.renderToString(tex.trim(), {
      displayMode: display,
      throwOnError: true,
      strict: "ignore",
      output: "html",
      trust: (ctx) => ctx.command === "\\htmlClass"
    });
  } catch (e) {
    bad.push(tex.trim() + "  ->  " + e.message.split("\n")[0]);
    return '<span style="color:red">' + tex + "</span>";
  }
}

s = s.replace(/\\\[([\s\S]*?)\\\]/g, (m, t) => { nD++; return render(t, true); });
// Inline maths followed by punctuation is kept on one line with it. Chrome
// otherwise breaks the line between a formula and the full stop after it.
s = s.replace(/\\\(([\s\S]*?)\\\)([.,;:!?]+)?/g, (m, t, p) => {
  nI++;
  const k = render(t, false);
  return p ? '<span class="nw">' + k + p + "</span>" : k;
});

// strip the woff and ttf sources from katex.css: we ship woff2 only
const cssIn = fs.readFileSync(path.join(__dirname, "node_modules/katex/dist/katex.min.css"), "utf8");
const css = cssIn
  .replace(/,\s*url\(fonts\/[^)]+\.woff\)\s*format\("woff"\)/g, "")
  .replace(/,\s*url\(fonts\/[^)]+\.ttf\)\s*format\("truetype"\)/g, "");
fs.writeFileSync(path.join(path.dirname(OUT), "katex.css"), css);

fs.writeFileSync(OUT, s);
console.log("display:", nD, " inline:", nI, " bytes:", s.length, " css:", css.length);
if (bad.length) { console.log("FAILED:"); bad.forEach(b => console.log("  " + b)); process.exit(1); }

// ---- self-hosted text fonts -------------------------------------------
const FD = path.join(path.dirname(OUT), "fonts");
const want = [
  ["IBM Plex Sans Condensed", "ibm-plex-sans-condensed", [500,600,700], "normal"],
  ["IBM Plex Mono",           "ibm-plex-mono",           [400,500,600], "normal"],
  ["Source Serif 4",          "source-serif-4",          [400,600],     "normal"],
  ["Source Serif 4",          "source-serif-4",          [400],         "italic"]
];
let fcss = "";
for (const [fam, slug, wts, style] of want) {
  for (const w of wts) {
    const f = `${slug}-latin-${w}-${style}.woff2`;
    fs.copyFileSync(path.join(__dirname, "node_modules/@fontsource", slug, "files", f),
                    path.join(FD, f));
    fcss += `@font-face{font-family:"${fam}";font-style:${style};font-weight:${w};`
          + `font-display:swap;src:url(fonts/${f}) format("woff2")}\n`;
  }
}
fs.writeFileSync(path.join(path.dirname(OUT), "fonts.css"), fcss);
console.log("font faces:", fcss.split("\n").length - 1);

// ---- the KaTeX fonts (woff2 only) --------------------------------------
const KF = path.join(__dirname, "node_modules/katex/dist/fonts");
let nk = 0;
for (const f of fs.readdirSync(KF)) {
  if (f.endsWith(".woff2")) { fs.copyFileSync(path.join(KF, f), path.join(FD, f)); nk++; }
}
console.log("KaTeX fonts:", nk);
console.log("written:", OUT);
