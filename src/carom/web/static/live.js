// AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
// Live column: a zoomed lens on the selected tank with the moves it rehearses, what it sees,
// thinks and presses, and a running log of the match. It reads the arena's blended frames
// (motion.js), each tank's `keys`, `brain` and `reflex` from the server, and the dodge
// rehearsal.
// Shared globals (S, $, esc, ctx, cell, toPx, useView, arenaView, draw helpers) come from
// game.js, which loads after this file; nothing here runs before game.js has loaded.
"use strict";

const LIVE = {
  pick: "auto",                  // "auto" or a tank index chosen by the viewer
  auto: 0, autoAt: -1e9,         // Auto's tank and when it last switched
  panelAt: 0, chipsKey: "", capKey: "",
  log: [], logDirty: true, feedSeen: new Set(),
  close: new Map(),              // tank -> open close call {t0, hp0, safe, entry}
  quiet: new Map(),              // tank -> step until which no new close call is logged
  reflexAt: new Map(),           // tank -> when its latest reflex-swapped keys are drawn
  prev: null,                    // previous state frame, for the log
};
const LENS_R = 3.4;              // metres from the selected tank to the lens edge
const AUTO_HOLD_MS = 2000;       // Auto keeps a tank at least this long
const CLOSE_SAFE = 1;            // a close call: at most this many of the 9 moves are safe
const CLOSE_STEPS = 22;          // resolved as dodged or hit within the 1.5 s horizon
const CLOSE_QUIET = 45;          // then 3 s before the same tank's next close call
const LOG_MAX = 40;
const REFLEX_HOLD_MS = 600;      // the "reflex" badge stays this long after the last swap
const NEAR_M = 6;                // "shells near it" radius
const MOVE_GLYPHS = { drive: ["↓", "–", "↑"], turn: ["←", "–", "→"], turret: ["⟲", "–", "⟳"] };
const WHO = { net: "Policy network", code: "LLM-written program", bot: "Scripted bot", human: "You" };

const liveOn = () => !document.querySelector(".layout").classList.contains("no-live");
const human = () => (S.mode === "play" ? 0 : -1);
const tag = (f, i) => `<b style="color:${tankColor(f, i)}">${esc(f.tanks[i].name)}</b>`;
const clearLine = (a, b) => {
  const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.25);
  for (let k = 1; k < n; k++) if (isWall(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)) return false;
  return true;
};

function liveReset() {
  Object.assign(LIVE, { pick: "auto", auto: S.mode === "play" ? 1 : 0, autoAt: -1e9, chipsKey: "",
                        capKey: "", log: [], logDirty: true, prev: null });
  LIVE.feedSeen.clear(); LIVE.close.clear(); LIVE.quiet.clear(); LIVE.reflexAt.clear();
}

function liveRound(m) {
  LIVE.prev = null; LIVE.close.clear(); LIVE.quiet.clear(); LIVE.reflexAt.clear();
  logPush("", `Match ${m.round} of ${S.rounds}: a new maze`, "sep");
}

// the time on the match card: minutes left in a deathmatch, seconds left in a duel
const clockOf = (m) => (m.time_left != null ? fmtClock(m.time_left) : Math.max(0, (900 - m.t) / 15).toFixed(1));

// ------------------------------------------------------------------ selection
function autoPick(v, now) {
  const tanks = v.f.tanks, ok = (i) => i !== human() && tanks[i] && tanks[i].alive;
  if (now - LIVE.autoAt < AUTO_HOLD_MS && ok(LIVE.auto)) return LIVE.auto;
  const hot = ((v.b && v.b.rehearsal) || []).filter((p) => ok(p.tank)).sort((p, q) => p.safe - q.safe)[0];
  let next = hot ? hot.tank : LIVE.auto;
  if (!ok(next)) next = tanks.findIndex((_, i) => ok(i));
  if (next < 0) next = Math.min(Math.max(0, LIVE.auto), tanks.length - 1);
  if (next !== LIVE.auto) { LIVE.auto = next; LIVE.autoAt = now; }
  return next;
}

function selectTank(i) { LIVE.pick = i; LIVE.chipsKey = ""; }

// ------------------------------------------------------------------ per animation frame
function drawLive(v, now) {
  if (!liveOn() || !v) return;
  const i = LIVE.pick === "auto" ? autoPick(v, now) : Math.min(LIVE.pick, v.f.tanks.length - 1);
  S.focus = i;                                         // the arena rings this tank
  drawLens(v, i);
  if (now - LIVE.panelAt < 100) return;                // text panels: 10 refreshes a second
  LIVE.panelAt = now;
  renderChips(v.f, i);
  const tb = (v.b || v.f).tanks[i];                    // what it decided for this stretch
  $("live-sees").innerHTML = sees(v.f, i);
  $("live-thinks").innerHTML = thinks(v, i, tb);
  const swapped = now - (LIVE.reflexAt.get(i) ?? -1e9);
  $("live-presses").innerHTML = presses(tb, tankColor(v.f, i), swapped >= 0 && swapped < REFLEX_HOLD_MS);
  if (LIVE.logDirty) renderLog();
}

function drawLens(v, i) {
  const lens = $("lens"), f = v.f, t = f.tanks[i];
  if (!t) return;
  useView({ ctx: lens.getContext("2d"), px: lens.width / (2 * LENS_R), x0: t.pos[0] - LENS_R,
            y1: t.pos[1] + LENS_R });
  ctx.fillStyle = "#e9ecef"; ctx.fillRect(0, 0, lens.width, lens.height);   // beyond the arena
  const [ax, ay] = toPx(0, G), [bx, by] = toPx(G, 0);
  ctx.fillStyle = "#ffffff"; ctx.fillRect(ax, ay, bx - ax, by - ay);
  drawZone(f);
  drawWalls();
  drawShellPaths(f);                                   // the lens always shows shell flight
  drawArena2(f, performance.now());                    // arena2.js: power-ups, mines, missiles
  const plan = planOf(v, i);
  if (plan) drawPlanPaths(plan, t);
  drawShells(f);
  f.tanks.forEach((tk, k) => drawTank(tk, tankColor(f, k)));
  useView(arenaView());
  const text = !t.alive ? (t.respawn != null ? `destroyed · back in ${Math.ceil(t.respawn)} s` : "destroyed")
    : plan ? (plan.safe ? `${plan.safe} of 9 moves safe for 1.5 s` : "no held move escapes")
    : i === human() ? "your tank" : "no shell can reach it within 1.5 s";
  const cls = "lens-cap" + (!t.alive || (plan && !plan.safe) ? " bad" : plan ? "" : " calm");
  if (text + cls !== LIVE.capKey) {
    LIVE.capKey = text + cls;
    $("lens-cap").textContent = text; $("lens-cap").className = cls;
  }
}

// ------------------------------------------------------------------ panels
function renderChips(f, sel) {
  const key = `${f.tanks.map((t) => t.name).join("|")}|${LIVE.pick}|${sel}`;
  if (key === LIVE.chipsKey) return;
  LIVE.chipsKey = key;
  $("live-chips").innerHTML = [`<button class="chip${LIVE.pick === "auto" ? " on" : ""}" data-pick="auto" title="Follow the tank in the most danger">Auto</button>`]
    .concat(f.tanks.map((t, i) => `<button class="chip${i === sel ? " sel" : ""}" data-pick="${i}" style="--c:${tankColor(f, i)}"><i></i>${esc(t.name)}</button>`)).join("");
}

function sees(f, i) {
  const me = f.tanks[i];
  if (!me || !me.alive) return "–";
  const near = f.shells.filter((s) => (s.owner !== i || s.bounces > 0)
    && Math.hypot(s.pos[0] - me.pos[0], s.pos[1] - me.pos[1]) < NEAR_M).length;
  let foe = -1, best = Infinity;
  f.tanks.forEach((t, k) => {
    const d = Math.hypot(t.pos[0] - me.pos[0], t.pos[1] - me.pos[1]);
    if (k !== i && t.alive && d < best) { best = d; foe = k; }
  });
  const shells = `<b>${near}</b> shell${near === 1 ? "" : "s"} within ${NEAR_M} m`
    + carries(me);
  if (foe < 0) return shells;
  const sight = clearLine(me.pos, f.tanks[foe].pos) ? "in sight" : "behind walls";
  return `${shells}<br>nearest: ${tag(f, foe)} <b>${best.toFixed(1)} m</b>, ${sight}`;
}

// Arena v2: the weapon it holds and the buffs still running.
function carries(t) {
  const parts = [t.weapon, t.shield > 0 ? `shield ${Math.ceil(t.shield)} s` : null,
    t.rapid > 0 ? `rapid fire ${Math.ceil(t.rapid)} s` : null, t.triple > 0 ? `triple shot ${Math.ceil(t.triple)} s` : null]
    .filter(Boolean);
  return parts.length ? `<br>carries: <b>${parts.map(esc).join(", ")}</b>` : "";
}

function thinks(v, i, tb) {
  if (!tb || !tb.alive) return "–";
  const brain = tb.brain || {}, color = tankColor(v.f, i);
  const ms = brain.kind && brain.kind !== "human" ? `<em>${(brain.ms || 0).toFixed(1)} ms</em>` : "";
  let html = `<div class="who">${WHO[brain.kind] || "–"}${ms}</div>`;
  if (brain.kind === "net") {
    html += winBar(S.shown[i]);
    if (brain.probs) html += probRows(brain.probs, tb.keys, color);
    else html += `<p class="note">Greedy Q-network: it takes the move with the highest value.</p>`;
  } else if (brain.kind === "code") {
    html += `<p class="note">Python written by the LLM decides every step (budget 10 ms).</p>`;
  }
  return i === human() ? html : html + matrix(planOf(v, i));
}

function winBar(v) {
  if (v == null) return "";
  const c = Math.max(-1, Math.min(1, v)), side = c >= 0 ? "left" : "right";
  return `<div class="win" title="The network's own estimate of its chance to win"><i><b style="${side}:50%;width:${(50 * Math.abs(c)).toFixed(1)}%;background:${c >= 0 ? WIN_COLOR : LOSE_COLOR}"></b></i><span>win ${Math.round((c + 1) * 50)}%</span></div>`;
}

function probRows(probs, keys, color) {
  const heads = [["drive", "Drive", MOVE_GLYPHS.drive], ["turn", "Turn", MOVE_GLYPHS.turn],
                 ["turret", "Turret", MOVE_GLYPHS.turret],
                 ["fire", "Fire", probs.fire.map((_, k) => String(k))]];
  return `<div class="probs">${heads.map(([h, label, glyphs], j) => `<div class="head"><span>${label}</span>${
    probs[h].map((p, k) => `<i class="${keys && keys[j] === k ? "pick" : ""}" style="--p:${p.toFixed(3)};--c:${color}" title="${Math.round(100 * p)}%"><b>${glyphs[k]}</b><em>${Math.round(100 * p)}</em></i>`).join("")}</div>`).join("")}</div>`;
}

// The rehearsal as a 3x3 board: rows drive (forward, none, back), columns turn (left, none,
// right); green = no shell hits that held move, red = hit, outlined = the move it pressed.
function matrix(plan) {
  if (!plan) return `<p class="note calm">No shell can reach it in the next 1.5 s.</p>`;
  const rows = [[2, "↑"], [1, "–"], [0, "↓"]], cols = [[0, "←"], [1, "–"], [2, "→"]];
  const box = (d, t) => {
    const m = plan.moves.find((x) => x.keys[0] === d && x.keys[1] === t);
    const on = plan.pressed[0] === d && plan.pressed[1] === t;
    const title = m.hit == null ? "safe for 1.5 s" : `hit after ${(m.hit / 15).toFixed(1)} s`;
    return `<i class="${m.hit == null ? "safe" : "hit"}${on ? " on" : ""}" title="${title}"></i>`;
  };
  return `<div class="matrix"><div class="grid"><span></span>${cols.map(([, g]) => `<span>${g}</span>`).join("")}${
    rows.map(([d, g]) => `<span>${g}</span>${cols.map(([t]) => box(d, t)).join("")}`).join("")}</div>
    <p><b>${plan.safe} of 9</b> moves held for 1.5 s avoid every shell in the air${plan.safe ? "" : ": none does"}. Outlined: what it pressed.</p></div>`;
}

// The keys it pressed; `swapped`: the dodge reflex changed its drive/turn a moment ago.
function presses(tb, color, swapped) {
  if (!tb || !tb.alive || !tb.keys) return "–";
  const [d, t, r, fire] = tb.keys;
  const key = (on, glyph, title) => `<span class="key${on ? " on" : ""}" title="${title}">${glyph}</span>`;
  const badge = swapped ? `<span class="reflex-badge" title="The dodge reflex swapped a drive or turn a shell would hit for the closest safe one">reflex</span>` : "";
  return `<div class="keys" style="--c:${color}"><div class="tee"><span></span>${key(d === 2, "↑", "forward")}<span></span>${
    key(t === 0, "←", "turn left")}${key(d === 0, "↓", "back")}${key(t === 2, "→", "turn right")}</div><div class="extra">${
    key(r === 0, "⟲", "turret left")}${key(r === 2, "⟳", "turret right")}${
    key(fire > 0, fire > 1 ? `●×${fire}` : "●", fire ? `fire ${fire}` : "fire")}</div>${badge}</div>`;
}

// ------------------------------------------------------------------ running log
function logPush(when, html, cls = "") {
  const entry = { when, html, cls, fresh: true };
  LIVE.log.unshift(entry);
  if (LIVE.log.length > LOG_MAX) LIVE.log.length = LOG_MAX;
  LIVE.logDirty = true;
  return entry;
}

function renderLog() {                       // only rows added since the last render slide in
  $("live-log").innerHTML = LIVE.log.map((e) => `<li class="${e.cls}${e.fresh ? " fresh" : ""}"><time>${e.when}</time><span>${e.html}</span></li>`).join("");
  LIVE.log.forEach((e) => { e.fresh = false; });
  LIVE.logDirty = false;
}

// Called for every state frame: volleys, hits, kills, and close calls resolved 1.5 s later.
function liveObserve(m) {
  const prev = LIVE.prev, when = clockOf(m);
  LIVE.prev = m;
  const drawnAt = performance.now() + renderDelay();   // when the canvas reaches this frame
  m.tanks.forEach((t, i) => { if (t.reflex) LIVE.reflexAt.set(i, drawnAt); });
  for (const e of m.feed || []) {                      // deathmatch kills (with the killer)
    if (LIVE.feedSeen.has(e.id)) continue;
    LIVE.feedSeen.add(e.id);
    const how = e.kind === "power-up" ? "✸ (power-up)" : e.ricochet ? "↯ (ricochet)" : "→";
    logPush(when, e.killer ? `<b style="color:${e.killer_color}">${esc(e.killer)}</b> ${how} <b style="color:${e.victim_color}">${esc(e.victim)}</b>`
      : `<b style="color:${e.victim_color}">${esc(e.victim)}</b> self-destructed`, "kill");
  }
  if (!prev || prev.tanks.length !== m.tanks.length) return;
  const before = new Map(prev.shells.map((s) => [s.id, s.age ?? 0])), fired = new Map();
  for (const s of m.shells) {
    const age = before.get(s.id);
    if (age == null || (s.age ?? 0) < age) fired.set(s.owner, (fired.get(s.owner) || 0) + 1);
  }
  for (const [o, n] of fired) if (n >= 3 && m.tanks[o]) logPush(when, `${tag(m, o)} fired a ${n}-shell volley`);
  m.tanks.forEach((t, i) => {
    const was = prev.tanks[i];
    if (!was || t.hp >= was.hp) return;
    if (t.hp > 0) logPush(when, `${tag(m, i)} hit: ${t.hp} HP left`, "bad");
    else if (!m.feed) logPush(when, `${tag(m, i)} destroyed`, "kill");
  });
  for (const [i, c] of LIVE.close) {                   // close calls: dodged or hit?
    const t = m.tanks[i];
    if (!t) { LIVE.close.delete(i); continue; }
    if (t.hp < c.hp0) { c.entry.html += " → hit"; c.entry.cls = "bad"; }
    else if (m.t - c.t0 >= CLOSE_STEPS) {      // with no safe held move, it escaped by switching keys
      c.entry.html += c.safe ? " → dodged" : " → escaped anyway"; c.entry.cls = "good";
    } else continue;
    LIVE.close.delete(i); LIVE.quiet.set(i, m.t + CLOSE_QUIET); LIVE.logDirty = true;
  }
  for (const p of m.rehearsal || []) {
    const busy = LIVE.close.has(p.tank) || m.t < (LIVE.quiet.get(p.tank) ?? -1);
    if (p.safe > CLOSE_SAFE || busy || p.tank === human() || !m.tanks[p.tank]) continue;
    const text = p.safe ? "only 1 of 9 held moves is safe" : "no held move is safe";
    const entry = logPush(when, `${tag(m, p.tank)} in a crossfire: ${text}`, "warn");
    LIVE.close.set(p.tank, { t0: m.t, hp0: m.tanks[p.tank].hp, safe: p.safe, entry });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("live-chips").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-pick]");
    if (b) selectTank(b.dataset.pick === "auto" ? "auto" : Number(b.dataset.pick));
  });
});
