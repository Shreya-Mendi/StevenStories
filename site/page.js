// Almighty Steven research page. Every number comes from results.json (built by scripts/research_page.py);
// this file only formats and lays it out. Sample frame credits come from media/samples/manifest.json.
"use strict";

const SIZE_NAMES = { ECS: "Extreme close-up", CS: "Close-up", MS: "Medium shot", FS: "Full shot", LS: "Long shot" };
const TIER_NAMES = { naive: "Naive", classical: "Classical", deep: "Deep", reference: "Reference" };

// --- data access and formatting ------------------------------------------------------------------

function get(obj, path) {
  return path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
}

function fmt(v, kind) {
  if (v === undefined || v === null) return "n/a";
  switch (kind) {
    case "int": return Number(v).toLocaleString("en-US");
    case "f1": return Number(v).toFixed(1);
    case "f2": return Number(v).toFixed(2);
    case "f3": return Number(v).toFixed(3);
    case "pct0": return Math.round(v * 100) + "%";
    case "pct1": return (v * 100).toFixed(1) + "%";
    case "usd2": return "$" + Number(v).toFixed(2);
    case "signed3": return (v >= 0 ? "+" : "") + Number(v).toFixed(3);
    case "sci": return Number(v).toExponential(0).replace(/e([+-])0?(\d)/, "e$1$2").replace("e+", "e");
    case "si": {
      const n = Number(v);
      if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
      if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
      if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
      return String(n);
    }
    default: return String(v);
  }
}

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v);
  }
  for (const kid of kids) if (kid != null) e.append(kid);
  return e;
}

function fillNumbers(R) {
  document.querySelectorAll("[data-num]").forEach((node) => {
    const v = get(R, node.dataset.num);
    if (v === undefined) {
      console.error("results.json has no", node.dataset.num);
      node.classList.add("missing");
    }
    node.textContent = fmt(v, node.dataset.fmt || "raw");
  });
}

// --- tables --------------------------------------------------------------------------------------

function tierCell(m) {
  return el("td", {}, el("span", { class: "tag" }, TIER_NAMES[m.tier] || m.tier), m.label);
}

function buildTable(table, head, rows, caption) {
  // rows: [{cells: [td, ...], values: [number|null,...]}]; best marks per numeric column (higher is better)
  const thead = el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col" }, h.label))));
  const best = head.map((h, i) => {
    if (!h.best) return null;
    // compare on the value as displayed (3 decimals), so rows that print the same are bold together
    const vals = rows.map((r) => r.values[i]).filter((v) => typeof v === "number").map((v) => +v.toFixed(3));
    return vals.length ? Math.max(...vals) : null;
  });
  const tbody = el("tbody");
  rows.forEach((r) => {
    const tr = el("tr");
    r.cells.forEach((cell, i) => {
      if (best[i] !== null && typeof r.values[i] === "number" && +r.values[i].toFixed(3) === best[i]) cell.classList.add("best");
      tr.append(cell);
    });
    tbody.append(tr);
  });
  table.replaceChildren(thead, tbody);
  if (caption) table.append(el("caption", {}, caption));
}

function numCell(v, kind) { return el("td", {}, fmt(v, kind)); }

function tableBreakdown(R, table) {
  const b = R.breakdown;
  const cols = [["boundary_exact", "Boundary F1"], ["boundary_within_1", "F1 within 1"], ["int_ext", "INT/EXT"],
                ["time_of_day", "Day / night"], ["shot", "Shot size"]];
  const head = [{ label: "Model" }, ...cols.map(([, label]) => ({ label, best: true }))];
  const rows = b.models.map((m) => {
    const t = b.test[m.key];
    return { cells: [tierCell(m), ...cols.map(([k]) => numCell(t[k], "f3"))], values: [null, ...cols.map(([k]) => t[k])] };
  });
  buildTable(table, head, rows, "Source: data/outputs/breakdown_{model}_test.json. Same 196 films for every row.");
}

function tableBreakdownSweep(R, table) {
  const s = R.breakdown.selection;
  const head = [{ label: "Run" }, { label: "Val F1 within 1", best: true }];
  const rows = s.sweep.map((r) => {
    const [mode, lr] = r.run.split("_lr");
    const label = (mode === "full" ? "Full fine-tune" : "Partial freeze") + ", LR " + fmt(Number(lr), "sci");
    return { cells: [el("td", {}, label), numCell(r.val_f1_within_1, "f3")], values: [null, r.val_f1_within_1] };
  });
  buildTable(table, head, rows, "Source: data/outputs/breakdown_dl_selection.json.");
}

function tableShotcheck(R, table) {
  const s = R.shotcheck;
  const head = [{ label: "Model" }, { label: "Test F1 (5)", best: true }, { label: "Test acc (5)", best: true },
                { label: "Test F1 (3)", best: true }, { label: "ShotBench F1 (5)", best: true },
                { label: "ShotBench F1 (3)", best: true }, { label: "Params" }, { label: "ms / image" }];
  const rows = s.models.map((m) => {
    const t = s.test[m.key], b = s.shotbench[m.key];
    const vals = [t.macro_f1_5, t.accuracy_5, t.macro_f1_3, b.macro_f1_5, b.macro_f1_3];
    return {
      cells: [tierCell(m), ...vals.map((v) => numCell(v, "f3")), numCell(t.params, "si"),
              numCell(t.ms_per_image, t.ms_per_image < 1 ? "f3" : "f1")],
      values: [null, ...vals, null, null],
    };
  });
  buildTable(table, head, rows, "Source: data/outputs/shotcheck_test_summary.json and shotcheck_shotbench_summary.json. " +
    "Reference rows are pretrained vision-language models, not one of the three tiers.");
}

function tableAnime(R, table) {
  const a = R.anime;
  const cols = [["macro_f1_5", "Macro-F1 (5)"], ["accuracy_5", "Accuracy (5)"], ["macro_f1_3", "Macro-F1 (3)"], ["accuracy_3", "Accuracy (3)"]];
  const head = [{ label: "Model" }, ...cols.map(([, label]) => ({ label, best: true }))];
  const rows = a.models.map((m) => {
    const t = a.test[m.key];
    return { cells: [tierCell(m), ...cols.map(([k]) => numCell(t[k], "f3"))], values: [null, ...cols.map(([k]) => t[k])] };
  });
  buildTable(table, head, rows, "Source: data/outputs/shotcheck_anime_test_summary.json. Fine-tuned rows start from the live-action ResNet.");
}

function tableSamples(M, table) {
  const head = [{ label: "File" }, { label: "Shown for" }, { label: "Credit" }, { label: "Size" }];
  const rows = M.files.map((f) => {
    const credit = f.link ? el("a", { href: f.link, rel: "noopener" }, f.credit) : f.credit;
    return { cells: [el("td", {}, f.file.split("/").pop()), el("td", {}, f.use), el("td", {}, credit),
                     el("td", {}, f.width + " x " + f.height)], values: [null, null, null, null] };
  });
  table.classList.add("text");
  buildTable(table, head, rows, M.rule);
}

function heatShotcheck(R, table) {
  const f = R.shotcheck.full_test;
  const head = el("tr", {}, el("th", { scope: "col" }, "True \\ predicted"), ...f.labels.map((l) => el("th", { scope: "col" }, l)));
  const tbody = el("tbody");
  f.confusion.forEach((row, i) => {
    const total = row.reduce((a, b) => a + b, 0);
    const tr = el("tr", {}, el("td", { class: "hd" }, f.labels[i]));
    row.forEach((c, j) => {
      const share = total ? c / total : 0;
      const td = el("td", { title: `True ${f.labels[i]}, predicted ${f.labels[j]}: ${c} of ${total} (${(share * 100).toFixed(1)}%)` }, String(c));
      td.style.background = `rgba(var(--heat), ${Math.max(share, 0.03).toFixed(3)})`;
      if (share > 0.55) td.style.color = "var(--heat-ink-strong)";
      tr.append(td);
    });
    tbody.append(tr);
  });
  table.replaceChildren(el("thead", {}, head), tbody);
}

// --- line charts ---------------------------------------------------------------------------------

function niceTicks(lo, hi, n = 5) {
  const step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(+v.toFixed(6));
  return ticks;
}

function lineChart(host, spec) {
  const W = 640, H = 300, m = { l: 52, r: spec.series.length > 1 ? 120 : 30, t: 14, b: 46 };
  const xs = spec.series[0].points.map((p) => p.x);
  const allY = spec.series.flatMap((s) => s.points.map((p) => p.y));
  const yLo = spec.yDomain ? spec.yDomain[0] : Math.min(...allY), yHi = spec.yDomain ? spec.yDomain[1] : Math.max(...allY);
  const tx = spec.xLog ? Math.log : (v) => v;
  const x0 = tx(Math.min(...xs)), x1 = tx(Math.max(...xs));
  const X = (v) => m.l + ((tx(v) - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - yLo) / (yHi - yLo)) * (H - m.t - m.b);
  const NS = "http://www.w3.org/2000/svg";
  const s = (tag, attrs = {}) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };

  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.title });
  const grid = s("g", { class: "grid" }), axis = s("g", { class: "axis" });
  niceTicks(yLo, yHi, 4).forEach((v) => {
    grid.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }));
    const t = s("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }); t.textContent = spec.fmtY(v); axis.append(t);
  });
  axis.append(s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
  xs.forEach((v) => {
    const t = s("text", { x: X(v), y: H - m.b + 18, "text-anchor": "middle" }); t.textContent = spec.fmtX(v); axis.append(t);
  });
  const xl = s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "lbl" }); xl.textContent = spec.xLabel;
  const yl = s("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "lbl", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` });
  yl.textContent = spec.yLabel;
  svg.append(grid, axis, xl, yl);

  const cross = s("line", { class: "cross", y1: m.t, y2: H - m.b });
  svg.append(cross);
  const markers = [];
  spec.series.forEach((ser) => {
    const g = s("g", { class: "series" });
    const d = ser.points.map((p, i) => (i ? "L" : "M") + X(p.x).toFixed(1) + " " + Y(p.y).toFixed(1)).join(" ");
    g.append(s("path", { d, style: `stroke: ${ser.color}` }));
    const ms = ser.points.map((p) => { const c = s("circle", { cx: X(p.x), cy: Y(p.y), r: 4.5, style: `fill: ${ser.color}` }); g.append(c); return c; });
    markers.push(ms);
    if (spec.series.length > 1) {
      const last = ser.points[ser.points.length - 1];
      const t = s("text", { x: X(last.x) + 10, y: Y(last.y) + 4 + (ser.labelNudge || 0), class: "end" });
      t.textContent = ser.short || ser.name; g.append(t);
    }
    svg.append(g);
  });

  const legend = spec.series.length > 1
    ? el("div", { class: "legend" }, ...spec.series.map((ser) => { const i = el("i"); i.style.background = ser.color; return el("span", {}, i, ser.name); }))
    : null;
  const tip = el("div", { class: "tip", role: "status" });
  const hit = s("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  svg.append(hit);

  function show(evt) {
    const r = svg.getBoundingClientRect(), px = ((evt.clientX - r.left) / r.width) * W;
    let k = 0; xs.forEach((v, i) => { if (Math.abs(X(v) - px) < Math.abs(X(xs[k]) - px)) k = i; });
    cross.setAttribute("x1", X(xs[k])); cross.setAttribute("x2", X(xs[k])); cross.style.opacity = 1;
    markers.forEach((ms) => ms.forEach((c, i) => c.setAttribute("r", i === k ? 6.5 : 4.5)));
    tip.replaceChildren(el("div", { class: "k" }, spec.tipX(xs[k])),
      ...spec.series.map((ser) => { const i = el("i"); i.style.background = ser.color; return el("div", {}, i, ser.name + ": ", el("b", {}, spec.fmtY(ser.points[k].y, true))); }));
    const hr = host.getBoundingClientRect();
    const left = (X(xs[k]) / W) * r.width + (r.left - hr.left);
    tip.style.left = Math.min(Math.max(left + 12, 4), hr.width - tip.offsetWidth - 4) + "px";
    tip.style.top = (r.top - hr.top + 8) + "px";
    tip.style.opacity = 1;
  }
  function hide() { cross.style.opacity = 0; tip.style.opacity = 0; markers.forEach((ms) => ms.forEach((c) => c.setAttribute("r", 4.5))); }
  hit.addEventListener("pointermove", show);
  hit.addEventListener("pointerdown", show);
  hit.addEventListener("pointerleave", hide);
  host.replaceChildren(...[legend, svg, tip].filter(Boolean));
}

function chartAnimeExperiment(R, host) {
  const e = R.anime.experiment;
  lineChart(host, {
    title: "Val macro-F1 by number of anime training frames, live-action start against ImageNet start",
    series: [
      { name: "Start from the live-action grader", short: "Live-action start", color: "var(--series-1)",
        points: e.live_action_start.map((p) => ({ x: p.train_frames, y: p.val_macro_f1 })), labelNudge: -4 },
      { name: "Start from ImageNet", short: "ImageNet start", color: "var(--series-2)",
        points: e.imagenet_start.map((p) => ({ x: p.train_frames, y: p.val_macro_f1 })), labelNudge: 6 },
    ],
    xLog: true, yDomain: [0.6, 0.8], xLabel: "Anime training frames (log scale)", yLabel: "Val macro-F1 (5 sizes)",
    fmtX: (v) => fmt(v, "int"), tipX: (v) => fmt(v, "int") + " training frames", fmtY: (v, tip) => Number(v).toFixed(tip ? 4 : 2),
  });
}

function chartBreakdownCurve(R, host) {
  const c = R.breakdown.training.curve;
  lineChart(host, {
    title: "ModernBERT val boundary F1 within one unit by training step",
    series: [{ name: "Val F1 within 1", color: "var(--series-1)", points: c.map((p) => ({ x: p.step, y: p.val_f1_within_1 })) }],
    xLog: false, yDomain: [0.86, 0.91], xLabel: "Training step", yLabel: "Val F1 within 1",
    fmtX: (v) => (v / 1000) + "k", tipX: (v) => "Step " + fmt(v, "int"), fmtY: (v, tip) => Number(v).toFixed(tip ? 4 : 2),
  });
}

// --- sample frames and error cards -----------------------------------------------------------------

function sampleStrip(M, host) {
  const order = ["ECS", "CS", "MS", "FS", "LS"];
  const byFile = Object.fromEntries(M.files.map((f) => [f.file, f]));
  host.replaceChildren(...order.map((k) => {
    const f = byFile[`media/samples/class_${k}.jpg`];
    if (!f) return null;
    return el("figure", {},
      el("img", { src: f.file, alt: `${SIZE_NAMES[k]} example from a film trailer`, loading: "lazy", width: f.width, height: f.height }),
      el("figcaption", {}, el("b", {}, k + " "), SIZE_NAMES[k], el("div", { class: "credit" }, el("a", { href: f.link, rel: "noopener" }, f.credit))));
  }).filter(Boolean));
}

function errorCards(R, M, host) {
  const byFile = Object.fromEntries(M.files.map((f) => [f.file, f]));
  host.replaceChildren(...R.anime.errors.written_up.map((e, i) => {
    const f = byFile[e.image] || {};
    const name = e.franchise.replace(/\b\w/g, (c) => c.toUpperCase());
    return el("article", { class: "err" },
      el("img", { src: e.image, alt: `Anime frame from ${name}, labeled ${e.label}, predicted ${e.pred}`, loading: "lazy" }),
      el("div", { class: "lp" }, `#${i + 1} · label `, el("b", {}, e.label), " · predicted ", el("b", {}, e.pred),
         ` · ${e.classes_apart} ${e.classes_apart === 1 ? "size" : "sizes"} off`),
      el("p", {}, e.cause),
      el("p", { class: "mit" }, el("b", {}, "Mitigation: "), e.mitigation),
      el("div", { class: "credit" }, f.link ? el("a", { href: f.link, rel: "noopener" }, f.credit) : name));
  }));
}

function credits(M) {
  const byFile = Object.fromEntries(M.files.map((f) => [f.file, f]));
  document.querySelectorAll("[data-credit]").forEach((node) => {
    const f = byFile[node.dataset.credit];
    if (f) node.replaceChildren(f.link ? el("a", { href: f.link, rel: "noopener" }, f.credit) : f.credit);
  });
}

// --- the clickable pipeline ----------------------------------------------------------------------

function pipeline() {
  const nodes = [...document.querySelectorAll(".node[data-stage]")];
  const articles = [...document.querySelectorAll("[data-stage-article]")];
  const hint = document.getElementById("stage-hint");
  const panel = document.getElementById("stage-panel");

  function open(stage, scroll) {
    let found = false;
    articles.forEach((a) => { const on = a.id === "stage-" + stage; a.hidden = !on; found = found || on; });
    nodes.forEach((n) => n.setAttribute("aria-expanded", String(n.dataset.stage === stage && found)));
    hint.hidden = found;
    if (found) {
      history.replaceState(null, "", "#stage-" + stage);
      if (scroll) panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }
  function close() {
    articles.forEach((a) => (a.hidden = true));
    nodes.forEach((n) => n.setAttribute("aria-expanded", "false"));
    hint.hidden = false;
    history.replaceState(null, "", "#pipeline");
  }
  nodes.forEach((n) => n.addEventListener("click", () => {
    if (n.getAttribute("aria-expanded") === "true") close(); else open(n.dataset.stage, true);
  }));
  document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", close));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && hint.hidden) close(); });
  // in-panel links to other stages, e.g. href="#stage-shotcheck"
  document.addEventListener("click", (e) => {
    const a = e.target.closest('a[href^="#stage-"]');
    if (a) { e.preventDefault(); open(a.getAttribute("href").slice(7), true); }
  });
  if (location.hash.startsWith("#stage-")) {
    open(location.hash.slice(7), false);
    document.getElementById("pipeline").scrollIntoView();
  }
}

// --- boot ----------------------------------------------------------------------------------------

async function main() {
  pipeline();
  const [R, M] = await Promise.all([
    fetch("results.json").then((r) => r.json()),
    fetch("media/samples/manifest.json").then((r) => r.json()).catch(() => ({ files: [], rule: "" })),
  ]);
  fillNumbers(R);
  const tables = { breakdown: tableBreakdown, "breakdown-sweep": tableBreakdownSweep, shotcheck: tableShotcheck, anime: tableAnime };
  document.querySelectorAll("table[data-table]").forEach((t) => {
    if (t.dataset.table === "samples") tableSamples(M, t); else tables[t.dataset.table](R, t);
  });
  document.querySelectorAll("table[data-heat]").forEach((t) => heatShotcheck(R, t));
  const charts = { "anime-experiment": chartAnimeExperiment, "breakdown-curve": chartBreakdownCurve };
  document.querySelectorAll("[data-chart]").forEach((h) => charts[h.dataset.chart](R, h));
  document.querySelectorAll('[data-samples="class"]').forEach((h) => sampleStrip(M, h));
  document.querySelectorAll('[data-errors="anime"]').forEach((h) => errorCards(R, M, h));
  credits(M);
  document.documentElement.dataset.ready = "1";
}

main().catch((err) => { console.error(err); document.documentElement.dataset.ready = "error"; });
