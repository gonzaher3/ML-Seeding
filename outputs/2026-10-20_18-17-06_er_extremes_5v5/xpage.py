"""Builds the results page (one self-contained HTML file) from the analysis outputs."""
import base64
import json
import math

import numpy as np
import pandas as pd

from xtreme import OUT

FAMILY_INFO = {
    "repo": "The 40 features the repo's model already uses (from the v6 cache).",
    "g1": "Whole-graph stats of G1 (same for all 20 seed sets of a graph).",
    "g2": "Whole-graph stats of G2.",
    "gdiff": "How different G1 and G2 look as whole graphs (|G1 - G2| and direct comparisons).",
    "deg": "Seed degrees in G1: order statistics, spread, percentile rank.",
    "nbr": "The seeds' neighbourhoods: 2-hop balls, neighbour degrees, density / volume / conductance of the 1-ball.",
    "witness": "c_t = how many seeds a non-seed vertex t touches in G1. Vertices with c_t >= 2 are the likely first matches.",
    "wclust": "Structure among the likely first matches W2 = {c_t >= 2}: edges, components, who they would unlock next.",
    "pairs": "Seed-to-seed structure in G1: edges, distances, common neighbours, resistance, co-neighbour groups.",
    "clust": "Clustering and triangles around the seeds.",
    "cent": "Node centralities of the seeds (betweenness, closeness, PageRank, Katz, core number, ...).",
    "group": "Centrality of the seed set as one unit (group closeness / harmonic / betweenness).",
    "cover": "How far the rest of G1 is from the nearest seed.",
    "spec": "Where the seeds sit in G1's eigenvectors (leverage, volume of the seed rows, Fiedler vector).",
    "diff": "Random walks and diffusion from the seeds (personalized PageRank, heat kernel, hitting time, walk counts).",
    "boot": "Bootstrap percolation in G1 from the seeds: keep adding vertices with >= r active neighbours.",
    "comm": "Louvain communities of G1 that the seeds land in.",
    "sig": "Seed signatures: the set of seeds each vertex touches; collisions = vertices the seeds cannot tell apart.",
    "tie": "How well the matcher's degree tie-break can tell the likely first matches apart.",
    "expect": "Expected starting scores from G1 alone, using the ER noise model (p, rho): correct vs wrong candidates, impostors.",
    "thin": "Bootstrap percolation on G1 with each edge kept with probability 0.624 (a stand-in for the shared-edge graph).",
    "simland": "Starting scores on 20 simulated G2 drawn from G1 with the noise model (no S2 needed).",
    "earlysim": "First 20 matches of the real matcher on 10 simulated G2s: how often the early matches are right.",
    "selfsim": "Full matcher runs on simulated G2s (10 per seed set; 100 for the chosen 10): simulated success rate.",
    "r2": "Round 2, aimed at the mechanism: exact chance (from G1 + noise model) that some correct pair starts with score >= k, that no wrong pair does, and both.",
    "s2": "The seeds' partners S2 inside G2 (degree, clustering, spread).",
    "signal": "How many of each seed's edges survive into G2 (needs the true matching).",
    "land": "The true starting score landscape: correct vs wrong candidate pairs, and the chance the first pick is right.",
    "iboot": "Bootstrap percolation on the true shared-edge graph (edges present in both G1 and G2).",
    "realized": "How correlated this particular G1 / G2 pair turned out (needs the true matching).",
    "run": "How the cached matcher run went: rounds, early mistakes, ties.",
    "luck": "Same seeds, same graphs, fresh tie-break randomness: share of re-runs that succeed (>= 0.9).",
    "placebo": "Pure random numbers. Shows how often noise alone splits 5 vs 5.",
}

TIER_INFO = {
    "A": "Allowed: G1 + S1, or whole-graph stats of G1 / G2.",
    "A-sim": "Allowed if the noise model (p, rho) is known: simulates G2 from G1, never looks at G2 or S2.",
    "B": "Diagnostic only: uses S2 or the true matching. Off limits for the model.",
    "C": "The matcher run itself. Outcome-adjacent; explains, can't predict.",
    "placebo": "Pure noise, for calibration.",
}


def img_b64(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def build(figures, findings_html, ten_rows, stats):
    res = pd.read_csv(OUT / "comparison.csv")
    cols = (["feature", "family", "tier", "graph_level", "auc_5v5", "sep_5v5", "within_sep_5v5", "effect_sd",
             "spearman_all", "spearman_within", "spearman_within_se", "spearman_graph_level",
             "auc_success_vs_fail", "pop_mean", "pop_sd", "pop_n"]
            + [f"best{i}" for i in range(1, 6)] + [f"worst{i}" for i in range(1, 6)]
            + [f"best{i}_pct" for i in range(1, 6)] + [f"worst{i}_pct" for i in range(1, 6)]
            + [f"best{i}_gpct" for i in range(1, 6)] + [f"worst{i}_gpct" for i in range(1, 6)])
    cols = [c for c in cols if c in res.columns]
    data = [{c: clean(r[c]) for c in cols} for _, r in res.iterrows()]

    fig_html = "\n".join(
        f"""<figure id="{fid}">
  <img class="img-light" src="{img_b64(light)}" alt="{alt}">
  <img class="img-dark" src="{img_b64(dark)}" alt="{alt}">
  <figcaption>{cap}</figcaption>
</figure>""" for fid, light, dark, alt, cap in figures)

    ten_html = "\n".join(
        f"<tr class='{r['group']}'><td><span class='dot {r['group']}'></span>{r['label']}</td>"
        f"<td class='num'>{r['graph_id']}</td><td class='num'>{r['seed_set']}</td>"
        f"<td class='num'>{r['seeds']}</td><td class='num'>{r['match_ratio']:.4f}</td>"
        f"<td class='num'>{r['rerun']}</td><td class='num'>{r['graph_mean']:.2f}</td></tr>"
        for r in ten_rows)

    fam_html = "\n".join(f"<dt><code>{k}</code></dt><dd>{v}</dd>" for k, v in FAMILY_INFO.items())
    tier_html = "\n".join(f"<li><span class='chip t-{k.replace('-', '')}'>{k}</span> {v}</li>"
                          for k, v in TIER_INFO.items())

    page = TEMPLATE
    for key, val in {
        "__FIGURES__": fig_html, "__FINDINGS__": findings_html, "__TEN__": ten_html,
        "__FAMILIES__": fam_html, "__TIERS__": tier_html, "__DATA__": json.dumps(data, separators=(",", ":")),
        "__FAMILY_JSON__": json.dumps(FAMILY_INFO), **{f"__{k.upper()}__": str(v) for k, v in stats.items()},
    }.items():
        page = page.replace(key, val)
    (OUT / "page.html").write_text(page, encoding="utf-8")
    print(f"page: {len(page) / 1e6:.2f} MB")


TEMPLATE = r"""<title>ER Seed-Set Extremes</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap">
<style>
/* Layout: one reading column for the story, a full-width scrolling table for the catalogue. */
:root {
  --bg: #fcfcfb; --bg-2: #f3f2ee; --fg: #0b0b0b; --fg-2: #52514e; --muted: #7a7873;
  --line: #e1e0d9; --best: #2a78d6; --worst: #eb6834; --hi: 42, 120, 214; --lo: 227, 73, 72;
  --chip-a: #dbe8f8; --chip-asim: #e4e0f7; --chip-b: #fbe3d6; --chip-c: #ecebe6; --chip-p: #f1f0ec;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #1a1a19; --bg-2: #232321; --fg: #f0efec; --fg-2: #c3c2b7; --muted: #9a9890;
  --line: #34332f; --best: #3987e5; --worst: #d95926; --hi: 57, 135, 229; --lo: 230, 103, 103;
  --chip-a: #1f3552; --chip-asim: #2d2a4d; --chip-b: #4a2a1d; --chip-c: #33322e; --chip-p: #2a2a27;
  color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #1a1a19; --bg-2: #232321; --fg: #f0efec; --fg-2: #c3c2b7; --muted: #9a9890;
  --line: #34332f; --best: #3987e5; --worst: #d95926; --hi: 57, 135, 229; --lo: 230, 103, 103;
  --chip-a: #1f3552; --chip-asim: #2d2a4d; --chip-b: #4a2a1d; --chip-c: #33322e; --chip-p: #2a2a27;
  color-scheme: dark; }
body { background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 15px; line-height: 1.55; }
.wrap { padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 28px 64px; max-width: 1180px; margin: 0 auto; display: grid; gap: 34px; }
.read { max-width: 74ch; }
h1, h2, h3 { text-wrap: balance; line-height: 1.2; margin: 0; }
h1 { font-size: 30px; font-weight: 700; letter-spacing: -0.01em; }
h2 { font-size: 21px; font-weight: 600; }
h3 { font-size: 16px; font-weight: 600; }
p { margin: 0; }
section { display: grid; gap: 14px; min-width: 0; }
.eyebrow { font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.lede { color: var(--fg-2); font-size: 16.5px; }
code, .mono { font-family: var(--mono); font-size: 0.88em; }
.num { font-variant-numeric: tabular-nums; text-align: right; font-family: var(--mono); font-size: 13px; }
.findings { display: grid; gap: 12px; padding: 0; margin: 0; list-style: none; }
.findings li { display: grid; grid-template-columns: 26px 1fr; gap: 10px; align-items: start; }
.findings .n { font-family: var(--mono); color: var(--muted); font-size: 13px; padding-top: 2px; }
.findings b { font-weight: 600; }
.scroll { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; min-width: 0; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { text-align: left; color: var(--fg-2); font-weight: 600; background: var(--bg-2); }
tr:last-child td { border-bottom: 0; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 8px; vertical-align: 1px; }
.dot.best { background: var(--best); } .dot.worst { background: var(--worst); }
figure { margin: 0; display: grid; gap: 8px; min-width: 0; }
figure img { width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); }
figcaption { color: var(--fg-2); font-size: 14px; max-width: 80ch; }
.img-dark { display: none; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) .img-dark { display: block; } :root:not([data-theme="light"]) .img-light { display: none; } }
:root[data-theme="dark"] .img-dark { display: block; } :root[data-theme="dark"] .img-light { display: none; }
.chip { display: inline-block; font-family: var(--mono); font-size: 11.5px; padding: 1px 7px; border-radius: 999px; color: var(--fg); }
.t-A { background: var(--chip-a); } .t-Asim { background: var(--chip-asim); } .t-B { background: var(--chip-b); }
.t-C { background: var(--chip-c); } .t-placebo { background: var(--chip-p); }
.tiers { list-style: none; padding: 0; margin: 0; display: grid; gap: 6px; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; }
.controls label { display: inline-flex; gap: 6px; align-items: center; font-size: 14px; color: var(--fg-2); cursor: pointer; }
.controls input[type=search] { font: inherit; font-size: 14px; padding: 6px 10px; border: 1px solid var(--line); border-radius: 6px;
  background: var(--bg); color: var(--fg); min-width: 0; width: 240px; max-width: 100%; }
input:focus-visible, th button:focus-visible, summary:focus-visible { outline: 2px solid var(--best); outline-offset: 2px; }
#cat { max-height: 78vh; overflow: auto; }
#cat table { font-size: 12.5px; }
#cat thead th { position: sticky; top: 0; z-index: 2; }
#cat th button { all: unset; cursor: pointer; display: inline-flex; gap: 4px; align-items: center; }
#cat th button[aria-sort]::after { content: attr(data-arrow); color: var(--muted); }
#cat td.feat { font-family: var(--mono); font-size: 12px; position: sticky; left: 0; background: var(--bg); z-index: 1; }
#cat thead th.feat { left: 0; z-index: 3; }
#cat td.v { font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; }
#cat td.sep { border-left: 1px solid var(--line); }
#cat .grp-b { color: var(--best); } #cat .grp-w { color: var(--worst); }
.count { color: var(--muted); font-size: 13px; }
details { border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px; }
details summary { cursor: pointer; font-weight: 600; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; margin: 12px 0 0; }
dt code { font-size: 13px; } dd { margin: 0; color: var(--fg-2); font-size: 14px; }
@media (max-width: 640px) { dl { grid-template-columns: 1fr; } dd { margin-bottom: 6px; } h1 { font-size: 25px; } }
.legend-row { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--fg-2); align-items: center; }
#fig-4_strips figcaption { max-width: none; display: grid; gap: 14px; }
.howto { background: var(--bg-2); border-radius: 8px; padding: 12px 16px; display: grid; gap: 8px; max-width: 86ch; }
.howto ul { margin: 0; padding-left: 18px; display: grid; gap: 5px; color: var(--fg); }
.panel-notes { margin: 0; padding: 0; list-style: none; display: grid; grid-template-columns: repeat(auto-fill, minmax(255px, 1fr)); gap: 12px 22px; }
.panel-notes li { display: grid; grid-template-columns: 24px 1fr; gap: 4px; font-size: 13.5px; color: var(--fg-2); min-width: 0; }
.panel-notes .n { font-family: var(--mono); color: var(--muted); }
.panel-notes b { color: var(--fg); font-weight: 600; }
.cols2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 16px; align-items: start; }
.cols2 td { white-space: normal; }
.swatch { display: inline-block; width: 28px; height: 12px; border-radius: 3px; vertical-align: -1px; margin-right: 6px; }
</style>

<div class="wrap">
<header class="read" style="display:grid; gap:10px">
  <div class="eyebrow">ER, 400 nodes, p = 0.06, rho = 0.6 · 9 random seeds · percolation matcher</div>
  <h1>The 5 best vs the 5 worst seed sets, on every feature I could think of</h1>
  <p class="lede">__N_FEATURES__ features (21 of them random-number placebos) compared across the 10 most extreme (graph, seed set) pairs out of 20,000. Then each feature is checked on __POP_N__ seed sets from 500 graphs, because with this many features some will split 5 vs 5 cleanly by pure chance.</p>
</header>

<section class="read">
  <h2>What I found</h2>
  <ol class="findings">__FINDINGS__</ol>
</section>

<section>
  <h2>The 10 seed sets</h2>
  <p class="read" style="color:var(--fg-2)">__N_PERFECT__ seed sets tie at a perfect 1.0 and __N_FLOOR__ tie at the floor of 0.0225 (only the 9 seeds right). I broke the ties by re-running the matcher 20 times on each with fresh tie-break randomness, keeping the most reliably perfect and the most reliably failed, one per graph.</p>
  <div class="scroll"><table>
    <thead><tr><th>seed set</th><th class="num">graph</th><th class="num">set</th><th class="num">G1 seed vertices</th><th class="num">match ratio</th><th class="num">re-runs reaching 0.9</th><th class="num">graph's mean match ratio</th></tr></thead>
    <tbody>__TEN__</tbody>
  </table></div>
</section>

__FIGURES__

__FOLLOWUP__

<section>
  <h2>Every feature</h2>
  <p class="read" style="color:var(--fg-2)">Cells under each seed set show its raw value, tinted by where it sits among all seed sets (blue = high percentile, red = low). <b>5v5 sep.</b> runs from -1 to +1: +1 means all 5 best are above all 5 worst. <b>own-graph sep.</b> is the same, but each seed set is ranked only against the other 19 seed sets of its own graph. <b>Spearman</b> is against match ratio on all __POP_N__ seed sets; <b>within-graph</b> averages it inside each graph, which is what ranking seed sets needs. Click a header to sort.</p>
  <ul class="tiers">__TIERS__</ul>
  <div class="controls" role="group" aria-label="Filter features">
    <input type="search" id="q" placeholder="Search feature or family" aria-label="Search feature or family">
    <label><input type="checkbox" class="tier" value="A" id="t-A" checked> A</label>
    <label><input type="checkbox" class="tier" value="A-sim" id="t-Asim" checked> A-sim</label>
    <label><input type="checkbox" class="tier" value="B" id="t-B" checked> B</label>
    <label><input type="checkbox" class="tier" value="C" id="t-C" checked> C</label>
    <label><input type="checkbox" class="tier" value="placebo" id="t-P" checked> placebo</label>
    <label><input type="checkbox" id="perfect"> only clean 5v5 splits</label>
    <span class="count" id="count"></span>
  </div>
  <div class="legend-row"><span><span class="swatch" style="background:rgba(var(--lo),.55)"></span>low percentile</span><span><span class="swatch" style="background:var(--bg-2)"></span>typical</span><span><span class="swatch" style="background:rgba(var(--hi),.55)"></span>high percentile</span></div>
  <div class="scroll" id="cat"><table>
    <thead><tr id="head"></tr></thead>
    <tbody id="body"></tbody>
  </table></div>
  <details>
    <summary>What each feature family measures</summary>
    <dl>__FAMILIES__</dl>
  </details>
</section>

<section class="read">
  <h2>How this was made</h2>
  <p style="color:var(--fg-2)">Data: the repo's v6 ER cache (1000 graphs x 20 random 9-seed sets). The cache stores features, not seed vertices, so every run was replayed from its RNG seed; all 20,000 replayed match ratios equal the cached ones. The population for the checks is graphs 0-499 (10,000 seed sets); luck and self-simulation re-runs, which cost ~0.2 s per matcher run, use graphs 0-59 (1,200 seed sets, 10 re-runs each; 100 for the chosen 10). The random-forest check uses the repo's default regularised forest, 5-fold cross-validation grouped by graph, trained on match ratio minus its graph's mean. Simulated G2s use the generator's own rule: each G1 edge survives with probability 0.624, each non-edge appears with probability 0.024. Scratch code, not in the repo; a copy sits next to the PNGs in outputs/.</p>
</section>
</div>

<script>
const DATA = __DATA__;
const FAM = __FAMILY_JSON__;
const COLS = [
  {k: "feature", t: "feature", cls: "feat"},
  {k: "tier", t: "tier"},
  ...[1,2,3,4,5].map(i => ({k: "best" + i, t: "best " + i, v: true, pct: "best" + i + "_pct", g: "b", sep: i === 1})),
  ...[1,2,3,4,5].map(i => ({k: "worst" + i, t: "worst " + i, v: true, pct: "worst" + i + "_pct", g: "w", sep: i === 1})),
  {k: "sep_signed", t: "5v5 sep.", n: true, sep: true},
  {k: "within_sep_5v5", t: "own-graph sep.", n: true},
  {k: "spearman_all", t: "Spearman", n: true, sep: true},
  {k: "spearman_within", t: "within-graph", n: true},
  {k: "auc_success_vs_fail", t: "AUC success vs fail", n: true},
];
DATA.forEach(d => { d.sep_signed = d.auc_5v5 == null ? null : 2 * d.auc_5v5 - 1; });
let sortKey = "default", sortDir = -1;

function fmt(v) {
  if (v == null) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(2);
  if (Number.isInteger(v)) return String(v);
  return a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(2) : v.toFixed(3);
}
function tint(p) {
  if (p == null) return "";
  const x = (p - 50) / 50, a = Math.min(0.6, Math.abs(x) * 0.6);
  return `background: rgba(var(${x >= 0 ? "--hi" : "--lo"}), ${a.toFixed(3)})`;
}
function head() {
  document.getElementById("head").innerHTML = COLS.map(c => {
    const cls = [c.cls, c.v || c.n ? "num" : "", c.sep ? "sep" : "", c.g === "b" ? "grp-b" : c.g === "w" ? "grp-w" : ""].join(" ");
    const s = sortKey === c.k ? ` aria-sort="${sortDir < 0 ? "descending" : "ascending"}" data-arrow="${sortDir < 0 ? "▼" : "▲"}"` : "";
    return `<th class="${cls}"><button data-k="${c.k}"${s}>${c.t}</button></th>`;
  }).join("");
  document.querySelectorAll("#head button").forEach(b => b.addEventListener("click", () => {
    const k = b.dataset.k;
    if (sortKey === k) sortDir = -sortDir; else { sortKey = k; sortDir = k === "feature" || k === "tier" ? 1 : -1; }
    render();
  }));
}
function render() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const tiers = new Set([...document.querySelectorAll(".tier:checked")].map(x => x.value));
  const perfect = document.getElementById("perfect").checked;
  let rows = DATA.filter(d => tiers.has(d.tier) && (!q || d.feature.toLowerCase().includes(q)) && (!perfect || d.sep_5v5 === 1));
  if (sortKey === "default") rows.sort((a, b) => (b.sep_5v5 - a.sep_5v5) || (Math.abs(b.spearman_all) - Math.abs(a.spearman_all)));
  else rows.sort((a, b) => {
    const x = a[sortKey], y = b[sortKey];
    if (x == null) return 1; if (y == null) return -1;
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * sortDir;
  });
  document.getElementById("body").innerHTML = rows.map(d => "<tr>" + COLS.map(c => {
    const cls = [c.cls, c.v || c.n ? "v" : "", c.sep ? "sep" : ""].join(" ");
    if (c.k === "feature") return `<td class="${cls}" title="${(FAM[d.family] || "").replace(/"/g, "&quot;")}">${d.feature}</td>`;
    if (c.k === "tier") return `<td><span class="chip t-${d.tier.replace("-", "")}">${d.tier}</span></td>`;
    if (c.v) return `<td class="${cls}" style="${tint(d[c.pct])}" title="percentile ${d[c.pct] == null ? "–" : d[c.pct].toFixed(0)}">${fmt(d[c.k])}</td>`;
    if (c.k === "spearman_within" && d.spearman_within_se != null) return `<td class="${cls}" title="± ${d.spearman_within_se.toFixed(3)} (standard error)">${fmt(d[c.k])}</td>`;
    return `<td class="${cls}">${fmt(d[c.k])}</td>`;
  }).join("") + "</tr>").join("");
  document.getElementById("count").textContent = `${rows.length} of ${DATA.length} features`;
  head();
}
document.getElementById("q").addEventListener("input", render);
document.querySelectorAll(".controls input[type=checkbox]").forEach(x => x.addEventListener("change", render));
render();
</script>
"""
