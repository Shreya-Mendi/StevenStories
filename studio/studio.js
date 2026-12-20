/* Almighty Steven studio: idea -> interview -> story card -> script -> shot list -> film.
   Plain JavaScript, no build step. Every piece of text from Claude or the writer is set with textContent,
   never as HTML. The server sends words, not scores, so this file only lays them out. */
"use strict";

const VIEWS = ["interview", "card", "script", "shots", "film"];
const STAGE_VIEW = { premises: "interview", questions: "interview", card: "card", script: "script", shots: "shots" };
const LABELS = { live_action: "Live action", anime: "Anime", one_scene: "One scene", short: "Short film, 5 scenes" };

const S = {
  status: null, story: null, slug: null, view: null, lastKey: "", poll: null, tick: null,
  sel: [], note: "", repick: false, pasteOpen: false, editing: {}, follow: false, lastAction: null,
  draft: { idea: "", mode: "live_action", length: "one_scene", tone: "", genres: [], audience: "all ages", premises: 4,
           scriptTitle: "", scriptMode: "live_action", script: "", pasteOpen: false },
  rc: { i: 0, playing: false, timer: null, speak: false, film: null },
};

/* --- tiny DOM helper ------------------------------------------------------------------------- */

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (k === "style") el.setAttribute("style", v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const $ = (sel) => document.querySelector(sel);
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function toast(text) {
  const t = h("div", { class: "toast", role: "alert", text });
  document.body.append(t);
  setTimeout(() => t.remove(), 6000);
}

async function api(method, path, body) {
  const r = await fetch(path, {
    method, headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = {};
  try { data = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) {
    const d = data.detail;
    throw new Error(typeof d === "string" ? d : "That did not work. Check the form and try again.");
  }
  return data;
}

/* --- routing -------------------------------------------------------------------------------- */

function go(hash) { if (location.hash !== hash) location.hash = hash; else route(); }

async function route() {
  stopFilm();
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  if (parts[0] === "s" && parts[1]) {
    const slug = decodeURIComponent(parts[1]);
    if (slug !== S.slug) { S.sel = []; S.note = ""; S.repick = false; S.editing = {}; S.pasteOpen = false; S.lastKey = ""; }
    S.slug = slug;
    try {
      S.story = await api("GET", `/api/stories/${encodeURIComponent(slug)}`);
    } catch (e) { toast(e.message); go("#/"); return; }
    S.view = VIEWS.includes(parts[2]) ? parts[2] : STAGE_VIEW[S.story.stage];
    S.lastKey = "";
    render();
    keepPolling();
  } else {
    S.slug = null; S.story = null; S.view = null;
    render();
  }
}

function keepPolling() {
  clearTimeout(S.poll);
  if (S.story && S.story.busy) S.poll = setTimeout(refresh, 1500);
}

async function refresh() {
  if (!S.slug) return;
  let v;
  try { v = await api("GET", `/api/stories/${encodeURIComponent(S.slug)}`); } catch (e) { return; }
  const wasBusy = S.story && S.story.busy;
  S.story = v;
  if (wasBusy && !v.busy && S.follow) {
    S.follow = false;
    const next = STAGE_VIEW[v.stage];
    if (next !== S.view) { go(`#/s/${encodeURIComponent(S.slug)}/${next}`); return; }
  }
  render();
  keepPolling();
}

async function act(path, body, { follow = true } = {}) {
  S.lastAction = { path, body };
  try {
    const v = await api("POST", path, body);
    S.story = v; S.follow = follow; S.lastKey = "";
    if (!v.busy && follow && STAGE_VIEW[v.stage] !== S.view) {
      go(`#/s/${encodeURIComponent(v.slug)}/${STAGE_VIEW[v.stage]}`);
      return v;
    }
    render(); keepPolling();
    return v;
  } catch (e) { toast(e.message); return null; }
}

/* --- frame: top bar, steps, busy bar ------------------------------------------------------------ */

function renderFrame() {
  const st = S.status;
  const pill = $("#claude-pill");
  if (st) {
    pill.className = `pill ${st.claude}`;
    pill.textContent = { connected: "Claude connected", rehearsal: "Rehearsal", offline: "Claude offline" }[st.claude];
    pill.title = st.words;
  }
  const v = S.story;
  $("#topbar-story").textContent = v ? v.title : "";
  const chip = $("#cost-chip");
  chip.hidden = !v;
  if (v) { chip.textContent = `Claude: ${v.cost.calls ? "$" + v.cost.dollars.toFixed(2) : "$0.00"}`; chip.title = v.cost.words; }

  const steps = $("#steps");
  steps.hidden = !v;
  if (v) {
    const reached = VIEWS.indexOf(STAGE_VIEW[v.stage]) + (v.stage === "shots" ? 1 : 0);
    steps.querySelectorAll("a").forEach((a) => {
      const i = VIEWS.indexOf(a.dataset.view);
      a.className = [i <= reached ? "reached" : "locked", a.dataset.view === S.view ? "active" : ""].join(" ");
      a.href = i <= reached ? `#/s/${encodeURIComponent(v.slug)}/${a.dataset.view}` : "javascript:void(0)";
    });
  }

  const busy = $("#busy");
  busy.hidden = !(v && v.busy);
  clearInterval(S.tick);
  if (v && v.busy) {
    $("#busy-words").textContent = v.busy.words;
    let secs = v.busy.seconds;
    const show = () => { $("#busy-time").textContent = `${secs} s`; secs += 1; };
    show();
    S.tick = setInterval(show, 1000);
  }
}

function render() {
  renderFrame();
  const v = S.story;
  const key = v ? JSON.stringify({ ...v, busy: v.busy && v.busy.step, view: S.view }) : "home";
  if (v && key === S.lastKey) return;      // nothing new: keep what the writer is typing
  S.lastKey = key;
  const main = $("#main");
  main.replaceChildren();
  if (!v) { main.append(homeView()); loadStories(); return; }
  const problem = errorCallout(v);
  if (problem) main.append(problem);
  const views = { interview: interviewView, card: cardView, script: scriptView, shots: shotsView, film: filmView };
  main.append(views[S.view](v));
}

function busyNow() { return Boolean(S.story && S.story.busy); }
function claudeOn() { return S.status && S.status.claude !== "offline"; }

function errorCallout(v) {
  if (!v.error || v.busy) return null;
  const actions = [S.lastAction ? h("button", { class: "btn small", text: "Try again", onclick: () => act(S.lastAction.path, S.lastAction.body) }) : null];
  if (v.error.fallback === "paste_scene") {
    actions.push(h("button", { class: "btn small primary", text: "Paste your own scene",
      onclick: () => { S.pasteOpen = true; S.lastKey = ""; go(`#/s/${encodeURIComponent(v.slug)}/card`); } }));
  } else if (v.error.fallback === "plan_by_rules") {
    actions.push(h("button", { class: "btn small primary", text: "Make a simple plan by rules",
      onclick: () => act(`/api/stories/${encodeURIComponent(v.slug)}/plan`, { by_rules: true }) }));
  } else if (v.error.fallback === "paste_script") {
    actions.push(h("button", { class: "btn small primary", text: "Paste your own script",
      onclick: () => { S.draft.pasteOpen = true; go("#/"); } }));
  }
  return h("div", { class: "callout warn spread", style: "margin-bottom:16px" },
    h("div", {}, h("b", { text: "That step did not finish. " }), v.error.words),
    h("div", { class: "row" }, actions));
}

/* --- home ------------------------------------------------------------------------------------------ */

function seg(options, value, onpick) {
  return h("div", { class: "seg" }, options.map(([val, label]) =>
    h("button", { type: "button", class: val === value ? "on" : "", text: label,
      onclick: (e) => { onpick(val); e.currentTarget.parentNode.querySelectorAll("button").forEach((b) => b.classList.remove("on")); e.currentTarget.classList.add("on"); } })));
}

function homeView() {
  const d = S.draft;
  const opts = (S.status && S.status.options) || { genres: [], audiences: ["all ages"] };
  const offline = S.status && S.status.claude === "offline";

  const idea = h("textarea", { class: "idea", placeholder: "A lonely lighthouse keeper finds a paper boat that sails against the wind.",
    oninput: (e) => { d.idea = e.target.value; } });
  idea.value = d.idea;

  const genres = h("div", { class: "chips" }, opts.genres.map((g) => h("button", {
    type: "button", class: "chip" + (d.genres.includes(g) ? " on" : ""), text: g,
    onclick: (e) => {
      d.genres = d.genres.includes(g) ? d.genres.filter((x) => x !== g) : [...d.genres, g];
      e.currentTarget.classList.toggle("on");
    } })));

  const start = h("button", { class: "btn primary", text: "Pitch me premises", disabled: offline,
    onclick: async (e) => {
      e.currentTarget.disabled = true;
      try {
        const v = await api("POST", "/api/stories", { idea: d.idea, mode: d.mode, length: d.length, tone: d.tone,
          genres: d.genres, audience: d.audience, premises: Number(d.premises) });
        d.idea = ""; S.follow = true;
        go(`#/s/${encodeURIComponent(v.slug)}/interview`);
      } catch (err) { toast(err.message); e.currentTarget.disabled = false; }
    } });

  const hero = h("section", { class: "panel hero stack" },
    h("h1", { text: "Start with one line." }),
    h("p", { class: "muted", text: "Write the idea for a short film. Claude pitches a few premises, asks a few questions until the story is pinned down, then writes the script and plans every shot." }),
    idea,
    h("div", { class: "grid-form" },
      h("label", { class: "field wide" }, h("span", { text: "Look" }),
        seg([["live_action", "Live action"], ["anime", "Anime"]], d.mode, (x) => { d.mode = x; })),
      h("label", { class: "field wide" }, h("span", { text: "Length" }),
        seg([["one_scene", "One scene"], ["short", "Short film, 5 scenes"]], d.length, (x) => { d.length = x; })),
      h("label", { class: "field wide" }, h("span", { text: "Tone (optional)" }),
        h("input", { type: "text", value: d.tone, placeholder: "warm, funny, a little sad", oninput: (e) => { d.tone = e.target.value; } })),
      h("label", { class: "field" }, h("span", { text: "Audience" }),
        h("select", { onchange: (e) => { d.audience = e.target.value; } },
          opts.audiences.map((a) => h("option", { value: a, text: a, selected: a === d.audience })))),
      h("label", { class: "field" }, h("span", { text: "Premises to see" }),
        h("select", { onchange: (e) => { d.premises = e.target.value; } },
          [2, 3, 4, 5, 6].map((n) => h("option", { value: n, text: n, selected: Number(d.premises) === n })))),
      h("div", { class: "field full" }, h("label", { class: "field" }, h("span", { text: "Genres (optional, pick any)" })), genres)),
    h("div", { class: "row" }, start,
      offline ? h("span", { class: "muted", text: "Claude is not connected here, so new pitches are off. Paste a script below instead." }) : null));

  const paste = pasteScriptPanel();
  const list = h("section", { class: "stack", style: "margin-top:28px" },
    h("h2", { text: "Your stories" }), h("div", { class: "story-list", id: "story-list" }, h("p", { class: "faint", text: "Loading..." })));
  return h("div", {}, hero, paste, list);
}

function pasteScriptPanel() {
  const d = S.draft;
  const ta = h("textarea", { class: "script-input", placeholder: "INT. LIGHTHOUSE KITCHEN - NIGHT\n\nRain on the window. ODA lifts the lid of a pot.\n\nODA\nYou came out round.",
    oninput: (e) => { d.script = e.target.value; } });
  ta.value = d.script;
  const det = h("details", { class: "panel paste", open: d.pasteOpen },
    h("summary", { text: "Already have a script? Paste it and skip the interview." }),
    h("div", { class: "stack", style: "margin-top:14px" },
      h("p", { class: "muted", text: "Use screenplay (Fountain) format: a scene heading like INT. KITCHEN - NIGHT, action lines, and each character's name in capitals above their line. It gets the same checks as a script Claude writes, and the shot list can be made by rules, so this works without Claude." }),
      h("div", { class: "grid-form" },
        h("label", { class: "field wide" }, h("span", { text: "Title" }),
          h("input", { type: "text", value: d.scriptTitle, oninput: (e) => { d.scriptTitle = e.target.value; } })),
        h("label", { class: "field wide" }, h("span", { text: "Look" }),
          seg([["live_action", "Live action"], ["anime", "Anime"]], d.scriptMode, (x) => { d.scriptMode = x; }))),
      ta,
      h("button", { class: "btn", text: "Use my script", onclick: async () => {
        try {
          const v = await api("POST", "/api/scripts", { fountain: d.script, title: d.scriptTitle, mode: d.scriptMode });
          d.script = ""; d.scriptTitle = "";
          go(`#/s/${encodeURIComponent(v.slug)}/script`);
        } catch (err) { toast(err.message); }
      } })));
  det.addEventListener("toggle", () => { d.pasteOpen = det.open; });
  return det;
}

async function loadStories() {
  let list = [];
  try { list = await api("GET", "/api/stories"); } catch (e) { /* leave the placeholder */ }
  const box = $("#story-list");
  if (!box) return;
  box.replaceChildren();
  if (!list.length) { box.append(h("p", { class: "faint", text: "No stories yet." })); return; }
  const stageWords = { premises: "Picking a premise", questions: "In the interview", card: "Story card ready",
    script: "Script written", shots: "Shot list ready" };
  for (const s of list) {
    box.append(h("button", { class: "story-tile", onclick: () => go(`#/s/${encodeURIComponent(s.slug)}`) },
      h("h3", { text: s.title }),
      h("div", { class: "idea-line", text: s.idea }),
      h("div", { class: "row", style: "margin-top:8px" },
        h("span", { class: "tag", text: stageWords[s.stage] }), h("span", { class: "tag", text: LABELS[s.mode] }),
        h("span", { class: "tag", text: `Claude ${s.cost}` }), s.busy ? h("span", { class: "tag", text: "working" }) : null)));
  }
}

/* --- interview --------------------------------------------------------------------------------------- */

function premiseCard(p, on, onclick) {
  return h("article", { class: "premise" + (on ? " on" : ""), onclick, tabindex: 0,
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onclick(); } } },
    h("span", { class: "num", text: p.n }),
    h("h3", { text: p.title }),
    h("p", { class: "logline", text: p.logline }),
    h("div", {}, p.genres.map((g) => h("span", { class: "tag", text: g })), h("span", { class: "tag", text: p.tone })),
    h("dl", {},
      h("dt", { text: "Where: " }), h("dd", { text: p.setting }),
      h("dt", { text: "Hook: " }), h("dd", { text: p.hook }),
      h("dt", { text: "Who: " }), h("dd", { text: p.characters.map((c) => `${c.name} (${c.role})`).join("; ") })),
    h("details", { onclick: (e) => e.stopPropagation() }, h("summary", { class: "faint", text: "The five beats" }),
      h("ol", {}, p.beats.map((b) => h("li", { text: b })))));
}

function interviewView(v) {
  const slug = encodeURIComponent(v.slug);
  const out = h("div", { class: "stack" });
  out.append(h("div", { class: "spread" },
    h("div", {}, h("h1", { text: "The interview" }), h("p", { class: "muted", text: `Your idea: ${v.idea}` })),
    h("div", { class: "faint", text: [LABELS[v.preferences.mode], LABELS[v.preferences.length], v.preferences.audience].join(", ") })));

  const choosing = !v.picked || S.repick;
  if (choosing) {
    if (!v.premises.length) {
      out.append(h("div", { class: "panel muted", text: v.busy ? "The premises will show up here in a moment." : "No premises yet." }));
      return out;
    }
    out.append(h("h2", { text: "Pick a premise" }),
      h("p", { class: "muted", text: "Pick one, or pick two to blend them. You can add a note either way." }));
    const grid = h("div", { class: "premises" });
    const redraw = () => { S.lastKey = ""; render(); };
    for (const p of v.premises) {
      grid.append(premiseCard(p, S.sel.includes(p.n), () => {
        S.sel = S.sel.includes(p.n) ? S.sel.filter((x) => x !== p.n) : [...S.sel, p.n].slice(-2);
        redraw();
      }));
    }
    out.append(grid);
    const titles = S.sel.map((n) => `${n}. ${v.premises[n - 1].title}`);
    const note = h("textarea", { placeholder: "A note for Claude, if you like: keep it in one room, make the ending hopeful...",
      style: "min-height:44px", oninput: (e) => { S.note = e.target.value; } });
    note.value = S.note;
    out.append(h("div", { class: "panel pick-bar stack" },
      h("div", { class: "spread" },
        h("div", {}, h("b", { text: !titles.length ? "Nothing picked yet." : titles.length === 1 ? `Going with ${titles[0]}` : `Blending ${titles.join(" and ")}` })),
        h("div", { class: "faint", text: v.step_costs.Premises || "" })),
      note,
      h("div", { class: "row" },
        h("button", { class: "btn primary", text: S.sel.length === 2 ? "Blend these two" : "Go with this one",
          disabled: !S.sel.length || busyNow() || !claudeOn(),
          onclick: () => { S.repick = false; act(`/api/stories/${slug}/pick`, { choices: S.sel, note: S.note }); } }),
        h("button", { class: "btn ghost", text: "Show me more premises", disabled: busyNow() || !claudeOn(),
          onclick: () => act(`/api/stories/${slug}/more`, null, { follow: false }) }),
        S.repick ? h("button", { class: "btn ghost", text: "Keep my earlier pick", onclick: () => { S.repick = false; S.lastKey = ""; render(); } }) : null)));
    return out;
  }

  out.append(h("div", { class: "panel spread" },
    h("div", {},
      h("div", { class: "faint", text: v.picked.titles.length > 1 ? "You are blending" : "You picked" }),
      h("h2", { text: v.picked.titles.join(" + ") }),
      v.picked.note ? h("p", { class: "muted", text: `Your note: ${v.picked.note}` }) : null),
    v.scenes.length ? null : h("button", { class: "btn small ghost", text: "Pick again",
      onclick: () => { S.repick = true; S.sel = [...v.picked.choices]; S.note = v.picked.note || ""; S.lastKey = ""; render(); } })));

  const qs = h("section", { class: "panel" }, h("div", { class: "spread" },
    h("h2", { text: "Questions" }), h("div", { class: "faint", text: v.step_costs.Questions || "" })));
  if (!v.rounds.length && !v.card) {
    qs.append(h("p", { class: "muted", text: v.busy ? "Claude is thinking of what to ask." : "No questions yet." }));
  }
  v.rounds.forEach((r, i) => {
    const open = v.open_round && i === v.rounds.length - 1;
    qs.append(h("h3", { class: "faint", style: "margin-top:10px", text: `Round ${i + 1}` }));
    if (!open) {
      r.questions.forEach((q) => qs.append(h("div", { class: "question answered" },
        h("div", { class: "q", text: q.question }), h("div", { class: "a", text: `Suggested: ${q.suggested_answer}` }))));
      qs.append(h("p", {}, h("b", { text: "Your answer: " }), r.answer));
      return;
    }
    const inputs = r.questions.map((q) => {
      const ta = h("textarea", { style: "min-height:52px" });
      ta.value = q.suggested_answer;
      qs.append(h("div", { class: "question" }, h("div", { class: "q", text: q.question }), ta));
      return ta;
    });
    qs.append(h("p", { class: "faint", text: `Each box starts with Claude's suggestion; change what you like. Claude asks at most ${v.rounds.length + v.rounds_left} rounds.` }),
      h("div", { class: "row" },
        h("button", { class: "btn primary", text: "Send my answers", disabled: busyNow() || !claudeOn(),
          onclick: () => {
            const text = r.questions.map((q, k) => {
              const a = inputs[k].value.trim();
              return `${k + 1}. ${q.question} ${a === q.suggested_answer || !a ? "Yes, as suggested: " + q.suggested_answer : a}`;
            }).join("\n");
            act(`/api/stories/${slug}/answer`, { text });
          } }),
        h("button", { class: "btn ghost", text: "Skip ahead to the story card", disabled: busyNow() || !claudeOn(),
          onclick: () => act(`/api/stories/${slug}/card`) })));
  });
  if (v.card) {
    qs.append(h("div", { class: "callout info row", style: "margin-top:12px" },
      h("span", { text: "The story is pinned down and the story card is written." }),
      h("button", { class: "btn small primary", text: "See the story card", onclick: () => go(`#/s/${slug}/card`) })));
  } else if (!v.open_round && v.rounds.length && !v.busy) {
    qs.append(h("div", { class: "row", style: "margin-top:12px" },
      h("button", { class: "btn primary", text: "Write the story card", disabled: !claudeOn(), onclick: () => act(`/api/stories/${slug}/card`) })));
  }
  out.append(qs);
  return out;
}

/* --- story card ---------------------------------------------------------------------------------------- */

function cardView(v) {
  const slug = encodeURIComponent(v.slug);
  const c = v.card;
  if (!c) return h("div", { class: "panel muted", text: v.busy ? "Claude is writing the story card." : "No story card yet. Finish the interview first." });
  const out = h("div", { class: "stack" });
  out.append(h("section", { class: "panel card-head" },
    h("div", { class: "stack" },
      h("div", { class: "faint", text: c.source === "pasted script" ? "Story card built from your script" : "Story card" }),
      h("h1", { text: c.title }),
      c.logline ? h("p", { class: "logline-big", text: c.logline }) : null,
      c.look ? h("p", { class: "muted" }, h("b", { text: "Look: " }), c.look) : null),
    h("div", { class: "stack" },
      h("div", {}, (c.genres || []).map((g) => h("span", { class: "tag", text: g })), c.tone ? h("span", { class: "tag", text: c.tone }) : null),
      h("div", { class: "faint", text: [LABELS[v.preferences.mode], LABELS[v.preferences.length]].join(", ") }),
      h("div", { class: "faint", text: v.step_costs["Story card"] || "" }))));

  out.append(h("section", { class: "panel stack" }, h("h2", { text: "Cast" }),
    h("div", { class: "cast" }, c.characters.map((p) => h("div", { class: "person stack" },
      h("div", { class: "spread" }, h("span", { class: "key", text: p.key }), h("span", { class: "faint", text: p.role })),
      p.description ? h("div", { text: p.description }) : h("div", { class: "faint", text: "No look written yet." }),
      h("div", { class: "faint", text: `Voice: ${v.voices[p.voice] || p.voice}` }))))));

  if (c.beats && c.beats.length) {
    out.append(h("section", { class: "panel stack" }, h("h2", { text: "Five beats" }),
      h("ol", { class: "beats" }, c.beats.map((b) => h("li", { text: b })))));
  }

  const scenes = h("section", { class: "panel" }, h("h2", { text: "Scenes" }));
  for (const s of c.scenes) {
    scenes.append(h("div", { class: "scene-row" },
      h("div", { class: "heading", text: s.heading }),
      s.summary ? h("div", { text: s.summary }) : null,
      h("div", { class: "faint", text: `Speaking: ${s.speakers.join(", ") || "nobody"}${s.also_present.length ? "; also there: " + s.also_present.join(", ") : ""}. Length: ${s.length}.` })));
  }
  out.append(scenes);

  const hasScript = v.scenes.length > 0;
  out.append(h("div", { class: "row" },
    hasScript ? h("button", { class: "btn primary", text: "Go to the script", onclick: () => go(`#/s/${slug}/script`) })
      : h("button", { class: "btn primary", text: "Write the script", disabled: busyNow() || !claudeOn(),
        onclick: () => act(`/api/stories/${slug}/write`) }),
    h("button", { class: "btn ghost", text: S.pasteOpen ? "Hide the paste box" : "Paste my own script instead",
      onclick: () => { S.pasteOpen = !S.pasteOpen; S.lastKey = ""; render(); } }),
    !claudeOn() ? h("span", { class: "muted", text: "Claude is not connected, so paste your own scene." }) : null));
  if (S.pasteOpen) out.append(pasteScenePanel(v));
  return out;
}

function pasteScenePanel(v) {
  const slug = encodeURIComponent(v.slug);
  const scenes = v.card.scenes;
  const pick = h("select", {}, scenes.map((s) => h("option", { value: s.scene_id, text: `${s.scene_id}  ${s.heading}` })));
  const ta = h("textarea", { class: "script-input" });
  const fill = () => {
    const s = scenes.find((x) => x.scene_id === pick.value);
    const w = v.scenes.find((x) => x.scene_id === pick.value);
    ta.value = w ? w.fountain : `${s.heading}\n\n`;
  };
  pick.addEventListener("change", fill);
  fill();
  return h("section", { class: "panel stack" },
    h("h3", { text: "Paste your own scene" }),
    h("p", { class: "muted", text: "Start with the scene heading from the card. Your scene gets the same checks as one Claude writes." }),
    h("label", { class: "field" }, h("span", { text: "Scene" }), pick), ta,
    h("button", { class: "btn primary", text: "Use my scene", onclick: async () => {
      const r = await act(`/api/stories/${slug}/scenes/${pick.value}`, { fountain: ta.value }, { follow: false });
      if (r) { S.pasteOpen = false; go(`#/s/${slug}/script`); }
    } }));
}

/* --- script --------------------------------------------------------------------------------------------- */

function pageView(scene) {
  const page = h("div", { class: "page" });
  page.append(h("div", { class: "el-heading", text: scene.page_heading || scene.heading }));
  for (const [kind, text] of scene.elements) page.append(h("div", { class: `el-${kind}`, text }));
  return page;
}

function checkMark(ok) { return h("span", { class: `mark ${ok ? "ok" : "flag"}`, text: ok ? "✓" : "!" }); }

function scriptView(v) {
  const slug = encodeURIComponent(v.slug);
  const out = h("div", { class: "stack" });
  if (!v.scenes.length) {
    out.append(h("div", { class: "panel muted", text: v.busy ? "Claude is writing the script." : "No script yet." }));
    return out;
  }
  const planButtons = h("div", { class: "row" },
    claudeOn() ? h("button", { class: "btn primary", text: v.shots.length ? "Plan the shots again" : "Plan the shots",
      disabled: busyNow(), onclick: () => act(`/api/stories/${slug}/plan`, { by_rules: false }) }) : null,
    h("button", { class: claudeOn() ? "btn ghost" : "btn primary", text: "Plan the shots by rules", disabled: busyNow(),
      title: "One wide shot to open, then one shot per spoken line. No Claude needed.",
      onclick: () => act(`/api/stories/${slug}/plan`, { by_rules: true }) }),
    v.shots.length ? h("button", { class: "btn ghost", text: "Go to the shot list", onclick: () => go(`#/s/${slug}/shots`) }) : null);
  out.append(h("div", { class: "spread" },
    h("div", {}, h("h1", { text: "Script" }), h("p", { class: "faint", text: v.step_costs.Script || "" })), planButtons));

  for (const sc of v.scenes) {
    const side = h("aside", { class: "panel stack" },
      h("h3", { text: "Checks" }),
      h("ul", { class: "checks" }, sc.checks.map((c) => h("li", {}, checkMark(c.ok), h("span", { text: c.text })))),
      h("p", { class: "faint", text: sc.source === "writer" ? "You wrote this scene." :
        `Written by Claude. ${sc.examples.length ? "For craft and format it was shown example scenes from " + sc.examples.join(", ") + "." : ""}` }));
    const editing = S.editing[sc.scene_id];
    if (editing) {
      const ta = h("textarea", { class: "script-input" });
      ta.value = sc.fountain;
      side.append(ta, h("div", { class: "row" },
        h("button", { class: "btn primary small", text: "Use this version", onclick: async () => {
          const r = await act(`/api/stories/${slug}/scenes/${sc.scene_id}`, { fountain: ta.value }, { follow: false });
          if (r) { delete S.editing[sc.scene_id]; S.lastKey = ""; render(); }
        } }),
        h("button", { class: "btn ghost small", text: "Cancel", onclick: () => { delete S.editing[sc.scene_id]; S.lastKey = ""; render(); } })));
    } else {
      side.append(h("div", { class: "row" },
        h("button", { class: "btn small", text: "Edit or paste my own", onclick: () => { S.editing[sc.scene_id] = true; S.lastKey = ""; render(); } }),
        claudeOn() ? h("button", { class: "btn small ghost", text: "Rewrite with Claude", disabled: busyNow(), onclick: () => {
          if (confirm("Claude rewrites the whole script. The shot list is cleared and planned again later. Go ahead?")) act(`/api/stories/${slug}/write`);
        } }) : null));
    }
    out.append(h("div", { class: "script-wrap" }, pageView(sc), side));
  }
  return out;
}

/* --- shot list ------------------------------------------------------------------------------------------- */

const FRAMING_MARK = { match: "ok", close: "close", wider: "flag", tighter: "flag" };

function framingLine(s) {
  if (s.framing_state === "done") {
    const f = s.framing;
    return h("div", { class: "check-line" }, h("span", { class: `mark ${FRAMING_MARK[f.verdict]}`, text: f.verdict === "match" ? "✓" : f.verdict === "close" ? "~" : "!" }), h("span", { text: f.text }));
  }
  const words = { pending: "Framing not checked yet.", unavailable: "The framing check is not available on this machine.",
    no_still: "The framing check runs once the still exists." }[s.framing_state];
  return h("div", { class: "check-line" }, h("span", { class: "mark wait", text: "?" }), h("span", { class: "muted", text: words }));
}

function textCard(s, note) {
  return h("div", { class: "textcard" },
    h("div", { class: "tc-size", text: s.size_words }),
    h("div", { class: "tc-beat", text: s.beat }),
    note ? h("div", { class: "tc-note", text: note }) : null);
}

function shotCard(s) {
  const frame = h("div", { class: "frame" });
  const ref = s.reference || {};
  const tabs = [["still", "Still", true], ["depth", "Reference depth", Boolean(ref.depth_url)], ["pose", "Reference pose", Boolean(ref.pose_url)]];
  let current = s.still_url ? "still" : ref.depth_url ? "depth" : "still";
  const tabBar = h("div", { class: "tabs" });
  const show = (which) => {
    current = which;
    frame.replaceChildren();
    if (which === "still") {
      frame.append(s.still_url ? h("img", { src: s.still_url, alt: s.beat, loading: "lazy" })
        : textCard(s, "No still yet. A text card stands in until the image is made."));
    } else {
      const url = which === "depth" ? ref.depth_url : ref.pose_url;
      frame.append(h("img", { class: "structure", src: url, loading: "lazy",
        alt: which === "depth" ? "Depth map of the reference frame, near is bright" : "Pose of the people in the reference frame" }));
    }
    frame.append(h("span", { class: "badge", text: s.id }), h("span", { class: "badge right", text: `${s.duration_s.toFixed(1)} s` }));
    tabBar.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.tab === which));
  };
  for (const [key, label, ok] of tabs) tabBar.append(h("button", { type: "button", "data-tab": key, text: label, disabled: !ok, onclick: () => show(key) }));
  show(current);

  const people = s.people_in_frame === 0 ? "no people" : plural(s.people_in_frame, "person", "people");
  return h("article", { class: "shot" }, frame, tabBar,
    h("div", { class: "shot-body" },
      h("div", { class: "shot-meta" },
        h("span", { class: "tag", text: `${cap(s.size_words)} (${s.scale})` }),
        h("span", { class: "tag", text: cap(s.move_words) }),
        h("span", { class: "tag", text: people })),
      h("div", { class: "beat", text: s.beat }),
      s.lines.length ? h("ul", { class: "lines" }, s.lines.map((l) => h("li", {}, h("b", { text: l.speaker }), l.text))) : null,
      s.reference && s.reference.words ? h("div", { class: "ref-line", title: `Reference ${s.reference.ref_id}`, text: `Reference: ${s.reference.words}` }) : null,
      framingLine(s)));
}

function shotsView(v) {
  const slug = encodeURIComponent(v.slug);
  const out = h("div", { class: "stack" });
  if (!v.shots.length) {
    out.append(h("div", { class: "panel stack" },
      h("p", { class: "muted", text: v.busy ? "The shots are being planned." : "No shot list yet." }),
      v.scenes.length && !v.busy ? h("div", { class: "row" },
        claudeOn() ? h("button", { class: "btn primary", text: "Plan the shots", onclick: () => act(`/api/stories/${slug}/plan`, { by_rules: false }) }) : null,
        h("button", { class: "btn", text: "Plan the shots by rules", onclick: () => act(`/api/stories/${slug}/plan`, { by_rules: true }) })) : null));
    return out;
  }
  const pending = v.shots.some((s) => s.framing_state === "pending");
  const runCheck = h("button", { class: "btn", text: "Run the framing check", disabled: busyNow(), onclick: async (e) => {
    e.currentTarget.disabled = true; e.currentTarget.textContent = "Checking the stills...";
    try {
      const r = await api("POST", `/api/stories/${slug}/framing`);
      if (r.words) toast(r.words);
      S.story = r.story; S.lastKey = ""; render();
    } catch (err) { toast(err.message); }
  } });
  out.append(h("div", { class: "spread" },
    h("div", { class: "stack" },
      h("h1", { text: "Shot list" }),
      h("p", { text: v.shots_summary }),
      h("p", { class: "faint", text: v.shot_plan_by === "rules" ? "Planned by rules (one wide shot, then one shot per line), not by Claude." : (v.step_costs["Shot plan"] || "") })),
    h("div", { class: "row" }, pending ? runCheck : null,
      h("button", { class: "btn primary", text: "Watch the film", onclick: () => go(`#/s/${slug}/film`) }))));

  const notes = [];
  if (v.framing_track_record) notes.push(h("p", {}, h("b", { text: "About the framing check. " }), `It reads each still's shot size with the shotcheck model. ${v.framing_track_record} Treat a flag as a reason to look, not a verdict.`));
  else if (!v.framing_available) notes.push(h("p", { class: "muted", text: "The framing check model is not on this machine, so stills are shown without it." }));
  if (!v.references_found) notes.push(h("p", { class: "faint", text: "References show up here once the reference finder has run for this story." }));
  else notes.push(h("p", { class: "faint", text: "Each reference comes from a real film frame, but only its structure is shown: the depth map (near is bright) and the pose of the people. The frame itself is never shown." }));
  if (notes.length) out.append(h("div", { class: "callout" }, notes));

  let scene = null, grid = null;
  for (const s of v.shots) {
    if (s.scene_id !== scene) {
      scene = s.scene_id;
      const sc = (v.card && v.card.scenes.find((x) => x.scene_id === scene)) || {};
      out.append(h("div", { class: "scene-label", text: `${scene}  ${sc.heading || ""}` }));
      grid = h("div", { class: "shots" });
      out.append(grid);
    }
    grid.append(shotCard(s));
  }
  return out;
}

/* --- film --------------------------------------------------------------------------------------------- */

function stopFilm() {
  clearTimeout(S.rc.timer);
  S.rc.playing = false;
  if (window.speechSynthesis) speechSynthesis.cancel();
}

function filmView(v) {
  const out = h("div", { class: "stack" });
  out.append(h("h1", { text: "The film" }));
  if (!v.shots.length) { out.append(h("div", { class: "panel muted", text: "The film comes after the shot list." })); return out; }
  const choices = [...v.films.map((f) => ({ key: f.name, label: f.label })), { key: "rough", label: "Rough cut" }];
  if (!S.rc.film || !choices.some((c) => c.key === S.rc.film)) S.rc.film = choices[0].key;
  const tabs = h("div", { class: "film-tabs" }, choices.map((c) => h("button", {
    class: "btn small" + (c.key === S.rc.film ? " primary" : ""), text: c.label,
    onclick: () => { stopFilm(); S.rc.film = c.key; S.lastKey = ""; render(); } })));
  out.append(tabs);
  if (S.rc.film !== "rough") {
    const f = v.films.find((x) => x.name === S.rc.film);
    out.append(h("div", { class: "screen" }, h("video", { src: f.url, controls: true, preload: "metadata" })),
      h("p", { class: "faint", text: `${f.label}, played from the cache (${f.name}).` }));
    return out;
  }
  out.append(roughCut(v));
  return out;
}

function roughCut(v) {
  const shots = v.shots;
  const screen = h("div", { class: "screen" });
  const timeline = h("div", { class: "timeline" });
  const total = shots.reduce((a, s) => a + s.duration_s, 0);
  shots.forEach((s, i) => timeline.append(h("div", { style: `flex:${s.duration_s}`, title: `${s.id}, ${s.duration_s.toFixed(1)} s`,
    onclick: () => { S.rc.i = i; showShot(i); } })));
  const playBtn = h("button", { class: "btn primary", text: "Play" });
  const speak = h("input", { type: "checkbox", checked: S.rc.speak, onchange: (e) => { S.rc.speak = e.target.checked; } });
  const where = h("span", { class: "faint" });

  function showShot(i) {
    const s = shots[i];
    screen.replaceChildren();
    const anim = `kb-${s.camera_move} ${s.duration_s}s ease-in-out both`;
    if (s.clip_url) {
      screen.append(h("video", { src: s.clip_url, autoplay: S.rc.playing, muted: true, playsinline: true }));
    } else if (s.still_url) {
      const img = h("img", { class: "kb", src: s.still_url, alt: s.beat });
      img.style.animation = S.rc.playing ? anim : "none";
      screen.append(img);
    } else {
      const tc = textCard(s, "Text card: no still for this shot yet.");
      tc.style.animation = S.rc.playing ? anim : "none";
      screen.append(tc);
    }
    if (s.lines.length) {
      screen.append(h("div", { class: "subtitle" }, s.lines.map((l, k) => [k ? h("br") : null, h("b", { text: l.speaker }), l.text])));
    }
    [...timeline.children].forEach((d, k) => { d.className = k < i ? "done" : k === i ? "now" : ""; });
    where.textContent = `Shot ${i + 1} of ${shots.length}: ${s.id}, ${s.size_words}, ${s.move_words}. ${Math.round(total * 10) / 10} s in all.`;
    if (S.rc.playing) {
      if (S.rc.speak && window.speechSynthesis) {
        speechSynthesis.cancel();
        s.lines.forEach((l) => speechSynthesis.speak(new SpeechSynthesisUtterance(l.text)));
      }
      clearTimeout(S.rc.timer);
      S.rc.timer = setTimeout(() => {
        if (S.rc.i + 1 < shots.length) { S.rc.i += 1; showShot(S.rc.i); }
        else { S.rc.playing = false; S.rc.i = 0; playBtn.textContent = "Play again"; }
      }, s.duration_s * 1000);
    }
  }

  playBtn.addEventListener("click", () => {
    if (S.rc.playing) { stopFilm(); playBtn.textContent = "Play"; showShot(S.rc.i); return; }
    S.rc.playing = true; playBtn.textContent = "Pause"; showShot(S.rc.i);
  });
  if (S.rc.i >= shots.length) S.rc.i = 0;
  showShot(S.rc.i);
  const stills = shots.filter((s) => s.still_url).length, clips = shots.filter((s) => s.clip_url).length;
  return h("div", { class: "stack" }, screen, timeline,
    h("div", { class: "row" }, playBtn, h("label", { class: "row faint" }, speak, "Read the lines aloud with this browser's voice"), where),
    h("p", { class: "faint", text: `Rough cut made in your browser from the shot list: ${clips} of ${shots.length} shots have a clip, ${stills} have a still. A shot without a clip moves its still with the planned camera move (Ken Burns); a shot without a still shows a text card.` }));
}

/* --- start -------------------------------------------------------------------------------------------- */

(async function start() {
  try { S.status = await api("GET", "/api/status"); } catch (e) { S.status = null; }
  window.addEventListener("hashchange", route);
  route();
})();
