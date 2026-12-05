// AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
// Carom broadcast client: showcase (free-for-all), watch (agent duel), play (you vs agent).
"use strict";

let G = 16;                                     // map size in metres (33 under Arena v2; init)
const $ = (id) => document.getElementById(id);
const canvas = $("arena");
const HELP = {
  showcase: "A 3-minute deathmatch between up to 7 agents: dead tanks respawn, most kills (Arena v2: most points) wins.",
  watch: "A 1v1 duel between two agents (the same setting as the research results).",
  play: "You against one agent. You only see what your tank can see.",
};

const S = {
  mode: "showcase", agents: [], picks: [], ws: null, walls: null, frame: null, info: [],
  board: [], round: 0, rounds: 0, radius: 0.35, hz: 15, keys: new Set(), aim: null,
  firing: false, sendTimer: null, prevHp: [], hits: [], prevAlive: [], spawns: [], researchOpen: false,
  shown: [],                                    // eased critic value per tank (AI vision)
  physHz: 30, maxBounces: 1, rules: "classic",   // from the server's init message
  repeat: 2,                                    // physics steps per control step (init)
  buf: [], seg: null, gap: 1000 / 15,           // recent frames for smooth motion (motion.js)
  view: null, focus: null,                      // the drawn frame; the live column's tank
  maxHp: 3, respawnS: 5,                        // Arena v2: 2 HP, respawn after 3 s (init)
};
const HIT_MS = 650;
const hpColor = (hp) => (hp >= S.maxHp ? "#2f855a" : 2 * hp >= S.maxHp ? "#d69e2e" : "#c53030");
const isV2 = () => S.rules === "arena_v2";
const SPAWN_MS = 900;
// shell physics for the path overlay; the server sends the match's real values in init
const WIN_COLOR = "#2f855a", LOSE_COLOR = "#c53030";
const esc = (v) => String(v).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));
const fmtClock = (sec) => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;

// ------------------------------------------------------------------ geometry
// A view maps world metres to a canvas: the arena (the whole map) or the live column's lens
// (a zoomed square around one tank). Every draw helper works in the current view.
const arenaView = () => ({ ctx: canvas.getContext("2d"), px: canvas.width / G, x0: 0, y1: G });
let V = arenaView(), ctx = V.ctx;
function useView(view) { V = view; ctx = view.ctx; }
const cell = () => V.px;                                          // pixels per metre
const toPx = (x, y) => [(x - V.x0) * V.px, (V.y1 - y) * V.px];   // world y points up
function worldAt(e) {                                             // mouse -> arena metres
  const rect = canvas.getBoundingClientRect(), A = arenaView();
  const px = (e.clientX - rect.left) * canvas.width / rect.width;
  const py = (e.clientY - rect.top) * canvas.height / rect.height;
  return [px / A.px + A.x0, A.y1 - py / A.px];
}
const tankColor = (f, i) => (f.tanks[i] && f.tanks[i].color) || (f.colors && f.colors[i]) || "#2b6cb0";
const isWall = (x, y) => {
  const ix = Math.floor(x), iy = Math.floor(y);
  return ix < 0 || iy < 0 || ix >= G || iy >= G || S.walls[ix][iy] === 1;
};

// ------------------------------------------------------------------ agents & picker
async function loadAgents() {
  try {
    S.agents = await (await fetch("/api/opponents")).json();
    defaultPicks();
    renderPicker();
    $("status").textContent = "ready";
  } catch (err) {
    $("status").textContent = "server unreachable";
  }
}

const ranked = (key) => S.agents.filter((a) => a[key]).sort((a, b) => a[key] - b[key]);
// The app's tank list (the user's choice): the showcase tanks and three bots up front, one
// research agent per training scheme (classic rules) folded away, generations as a preset.
const GROUPS = [["showcase", "Showcase tanks"], ["bot", "Bots"], ["research", "Research · classic rules"]];
function groupOf(a) {
  if (a.group) return a.group;                    // the exported registry says
  if (a.generation) return "generation";
  if (a.lineup || a.rules === "arena") return "showcase";
  return a.kind === "scripted" || (a.tier || "").toLowerCase() === "bot" ? "bot" : "research";
}
const listed = () => S.agents.filter((a) => groupOf(a) !== "generation");

function defaultPicks() {
  const lineup = ranked("lineup");
  if (S.mode === "showcase" && lineup.length >= 2) { S.picks = lineup.slice(0, 7).map((a) => a.id); return; }
  const front = listed().filter((a) => groupOf(a) !== "research");
  const need = S.mode === "showcase" ? Math.min(7, front.length) : S.mode === "watch" ? 2 : 1;
  S.picks = (lineup.length && S.mode === "play" ? lineup : front).slice(0, need).map((a) => a.id);
}

function agentColor(a, i) {
  return a.color || ["#2b6cb0", "#c53030", "#2f855a", "#b7791f", "#6b46c1"][i % 5];
}

function renderPicker() {
  const box = $("picker");
  box.innerHTML = "";
  if (S.mode === "showcase") {                  // one-click lineups for the demo
    const presets = [["The lineup", "lineup"], ["Generations", "generation"]]
      .filter(([, key]) => ranked(key).length >= 2);
    if (presets.length) {
      const row = document.createElement("div");
      row.className = "presets";
      presets.forEach(([label, key]) => {
        const b = document.createElement("button");
        b.className = "ghost";
        b.textContent = label;
        b.onclick = () => { S.picks = ranked(key).slice(0, 7).map((a) => a.id); renderPicker(); };
        row.appendChild(b);
      });
      box.appendChild(row);
    }
  }
  const agents = listed();
  for (const [group, title] of GROUPS) {
    const members = agents.filter((a) => groupOf(a) === group);
    if (!members.length) continue;
    const research = group === "research";
    const wrap = document.createElement(research ? "details" : "div");
    wrap.className = "group";
    if (research && (S.researchOpen || members.some((a) => S.picks.includes(a.id)))) wrap.open = true;
    if (research) wrap.addEventListener("toggle", () => { S.researchOpen = wrap.open; });
    wrap.innerHTML = research
      ? `<summary>${title} <small>${members.length}</small></summary><p class="hint">One agent per training scheme, by Elo tier. They play the classic rules (1 bounce, single shots, fog), so they can't share a match with the showcase tanks.</p>`
      : `<h3>${title}</h3>`;
    members.forEach((a) => {
      const el = document.createElement("button");
      const picked = S.picks.includes(a.id);
      el.className = "pick" + (picked ? " on" : "");
      el.setAttribute("aria-pressed", String(picked));
      const elo = a.elo == null ? "" : `${Math.round(a.elo)} Elo`;
      const note = a.subtitle || elo;
      el.title = note;                              // the whole note, if the card cuts it short
      el.innerHTML = `<span class="dot" style="--c:${agentColor(a, agents.indexOf(a))}"></span>
        <span class="pick-text"><b>${esc(a.label || a.id)}</b><small>${esc(note)}</small></span>
        <span class="tag">${esc((a.tier || a.kind || "").toUpperCase())}</span>`;
      el.onclick = () => togglePick(a.id);
      wrap.appendChild(el);
    });
    box.appendChild(wrap);
  }
  $("pick-count").textContent = `${S.picks.length} of ${maxPicks()}`;
  MapEditor.picksChanged();                     // the map size may depend on the picks
}

const rulesOf = (id) => (S.agents.find((a) => a.id === id) || {}).rules || "any";
// Agents share a match when they play the same rules, or one plays any rules (a bot) and the
// other is not an Arena v2 tank (bots don't play the seven-tank brawls).
const fits = (p, q) => p === q || (p === "any" && q !== "arena_v2") || (q === "any" && p !== "arena_v2");
function maxPicks() {
  return S.mode === "showcase" ? 7 : S.mode === "watch" ? 2 : 1;
}
function togglePick(id) {
  const max = maxPicks();
  if (S.picks.includes(id)) S.picks = S.picks.filter((x) => x !== id);
  else {
    const mine = rulesOf(id);
    const clash = (x) => !fits(mine, rulesOf(x));
    if (S.picks.some(clash)) {
      $("status").textContent = [mine, ...S.picks.map(rulesOf)].includes("arena_v2")
        ? "Arena v2 tanks only play with Arena v2 tanks" : "classic-rules agents can't share a match with Arena tanks";
    }
    S.picks = [...S.picks.filter((x) => !clash(x)), id].slice(-max);
  }
  renderPicker();
}

// ------------------------------------------------------------------ session
function start() {
  const need = S.mode === "showcase" ? 2 : S.mode === "watch" ? 2 : 1;
  if (S.picks.length < need) { $("status").textContent = `pick at least ${need}`; return; }
  const drawn = MapEditor.forStart();           // editor.js: null = a random map
  if (drawn === false) return;
  if (S.ws) S.ws.close();
  $("banner").classList.add("hidden");
  const q = new URLSearchParams({ mode: S.mode, rehearse: liveOn() ? "1" : "0",
                                  reflex: $("ov-reflex").checked ? "1" : "0" });
  if (S.mode === "showcase") {
    q.set("agents", S.picks.join(","));
    q.set("rounds", $("rounds").value);
    q.set("speed", $("speed").value);
  } else if (S.mode === "watch") {
    q.set("opponent_b", S.picks[0]);
    q.set("opponent", S.picks[1]);
  } else {
    q.set("opponent", S.picks[0]);
  }
  if (drawn) q.set("map", drawn);
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/play?${q}`);
  S.ws = ws;
  S.board = []; S.shown = [];
  let started = false, explained = false;
  ws.onmessage = (ev) => {
    if (S.ws !== ws) return;                     // late news from a match already replaced
    const m = JSON.parse(ev.data);
    if (m.type === "init") started = true;
    if (m.type === "error") { explained = true; showError(m.msg, !started); return; }
    onMessage(m);
  };
  ws.onclose = (ev) => {
    if (S.ws !== ws) return;                     // an earlier match closing late
    clearInterval(S.sendTimer);
    if (ev.code === 1008 && !explained) $("status").textContent = "rejected: too many games, wait a minute";
  };
  $("status").textContent = "connecting…";
}

function onMessage(m) {
  if (m.type === "init") {
    S.walls = m.walls; S.radius = m.cfg.radius; S.hz = m.cfg.hz || 15;
    S.physHz = m.cfg.physics_hz || 30; S.maxBounces = m.cfg.bounces ?? 1; S.rules = m.cfg.rules || "classic";
    S.repeat = m.cfg.action_repeat || 2; S.gap = 1000 / S.hz; motionReset(); liveReset();
    G = m.cfg.grid || m.walls.length; S.maxHp = m.cfg.max_hp || 3; S.respawnS = m.cfg.respawn_s || 5;
    $("ov-fog").disabled = S.rules !== "classic";  // fog of war is a classic rule only
    S.round = m.round || 1; S.rounds = m.rounds || 1;
    S.info = m.agents || [];
    $("status").textContent = m.mode === "showcase" ? "broadcasting" : "live";
    clearInterval(S.sendTimer);
    if (S.mode === "play") S.sendTimer = setInterval(sendInput, 1000 / 15);
  } else if (m.type === "round_start") {
    S.walls = m.walls; S.round = m.round; S.prevHp = []; S.hits = []; S.prevAlive = []; S.spawns = [];
    if (m.agents) S.info = m.agents;
    S.shown = []; motionReset(); liveRound(m);
  } else if (m.type === "state") {
    const now = performance.now(), shown = now + renderDelay();  // effects start when it is drawn
    m.tanks.forEach((tk, i) => {
      const before = S.prevHp[i];
      if (before != null && tk.hp < before) S.hits.push({ i, t0: shown, dmg: before - tk.hp, killed: tk.hp === 0 });
      if (S.prevAlive[i] === false && tk.alive) S.spawns.push({ i, t0: shown });
      S.prevHp[i] = tk.hp; S.prevAlive[i] = tk.alive;
      // the critic's estimate, clamped to [-1, 1] and eased so the live win bar doesn't flicker
      const v = tk.value == null || !tk.alive ? null : Math.max(-1, Math.min(1, tk.value));
      S.shown[i] = v == null || S.shown[i] == null ? v : S.shown[i] + 0.3 * (v - S.shown[i]);
    });
    S.frame = m; motionPush(m, now); liveObserve(m); hud(); renderBoard();
  } else if (m.type === "round_end") {
    S.board = m.scoreboard;
    const top = (m.standings || [])[0];
    const pts = top && top.points != null ? `${top.points} points · ` : "";
    const line = top ? `${pts}${top.kills} kills · ${top.deaths} deaths · ` : "";
    banner(m.winner ? `${m.winner} wins` : "Tied at the top", `${line}match ${m.round} of ${S.rounds}`, 3200);
    renderBoard();
  } else if (m.type === "end") {
    clearInterval(S.sendTimer);
    if (m.scoreboard) { S.board = m.scoreboard; renderBoard(); banner("Final standings", ""); }
    else banner({ human: "You win", agent: "Agent wins", a: "Blue wins", b: "Red wins" }[m.winner] || "Draw",
                m.points ? `${m.points[0]} : ${m.points[1]} points` : "");
    $("status").textContent = "finished";
  }
}

// The server's reason a match can't start (e.g. classic and Arena agents picked together), or
// why it dropped a message during a match.
function showError(msg, refused) {
  $("status").textContent = msg;
  if (refused) banner("Can't start this match", msg, 8000);
}

function banner(title, sub, ms = 1800) {
  const b = $("banner");
  b.innerHTML = `${esc(title)}<small>${esc(sub)}</small>`;
  b.classList.remove("hidden");
  clearTimeout(banner.t);
  banner.t = setTimeout(() => b.classList.add("hidden"), ms);
}

function sendInput() {
  if (!S.ws || S.ws.readyState !== WebSocket.OPEN) return;
  const k = S.keys;
  const drive = (k.has("w") || k.has("arrowup") ? 1 : 0) - (k.has("s") || k.has("arrowdown") ? 1 : 0);
  const turn = (k.has("a") || k.has("arrowleft") ? 1 : 0) - (k.has("d") || k.has("arrowright") ? 1 : 0);
  S.ws.send(JSON.stringify({ type: "input", drive, turn, aim: S.aim, fire: S.firing || k.has(" ") }));
}

// ------------------------------------------------------------------ HUD & scoreboard
function hud() {
  const f = S.frame;
  $("round").textContent = S.mode === "showcase" ? `${S.round}/${S.rounds}` : "1v1";
  const left = f.time_left != null ? f.time_left : Math.max(0, (900 - f.t) / 15);
  if (f.mode === "deathmatch") {
    $("time").textContent = fmtClock(left);
    $("zone").textContent = `respawn in ${S.respawnS} s`;
    $("zone").classList.remove("closing");
    return;
  }
  $("time").textContent = left.toFixed(1);
  const closing = f.zone < G / 2 - 1e-3;
  $("zone").textContent = closing ? `zone ${(2 * f.zone).toFixed(1)} m` : "zone open";
  $("zone").classList.toggle("closing", closing);
}

function tankIcon(color) {
  return `<svg width="34" height="38" viewBox="0 0 34 38" aria-hidden="true">
    <rect x="3" y="7" width="7" height="28" rx="2" fill="#2f3337"/><rect x="24" y="7" width="7" height="28" rx="2" fill="#2f3337"/>
    <rect x="7" y="10" width="20" height="22" rx="4" fill="${color}"/><rect x="15" y="1" width="4" height="16" rx="2" fill="#2f3337"/>
    <circle cx="17" cy="21" r="6" fill="${color}" stroke="#2f3337" stroke-width="2"/></svg>`;
}

function renderBoard() {
  const f = S.frame;
  const live = f ? f.tanks : [];
  let rows;
  if (S.mode === "showcase" && S.info.length) {
    rows = S.info.map((a, i) => {
      const b = S.board.find((x) => x.id === a.id) || { wins: 0 };
      const t = live[i] || {};
      const k = t.kills || 0, d = t.deaths || 0, rk = t.ricochet_kills || 0;
      const bank = rk ? ` · ${rk} ↯` : "";
      const state = t.alive === false && t.respawn != null ? `respawn ${t.respawn.toFixed(1)} s`
        : `${d} D · K/D ${(k / Math.max(1, d)).toFixed(1)}${bank}`;
      const wins = S.rounds > 1 ? ` · ${b.wins} W` : "";
      if (isV2()) {                                // Arena v2: kill points decide
        const total = S.rounds > 1 && b.points != null ? ` · Σ ${b.points}` : "";
        const st = t.alive === false && t.respawn != null ? `respawn ${t.respawn.toFixed(1)} s` : `${k} K · ${d} D`;
        return { i, name: a.name, color: a.color, sub: "", big: t.points || 0, d, unit: "pts",
                 small: st + wins + total, hp: t.hp, alive: t.alive !== false };
      }
      return { i, name: a.name, color: a.color, sub: "", big: k, d,
               unit: "kills", small: state + wins, hp: t.hp, alive: t.alive !== false };
    }).sort((p, q) => q.big - p.big || p.d - q.d);
  } else {
    rows = live.map((t, i) => (isV2() ? { i, name: t.name, color: t.color, sub: "", big: t.points || 0, unit: "pts",
                                          small: `${t.kills} K · ${t.deaths} D`, hp: t.hp, alive: t.alive !== false }
      : { i, name: t.name, color: t.color, sub: "", big: t.hp, unit: "HP", small: "", hp: t.hp, alive: t.alive }));
  }
  $("board").innerHTML = rows.map((r, i) => `
    <li class="slot${r.alive ? "" : " out"}${i === 0 && S.mode === "showcase" ? " lead" : ""}${r.i === S.focus ? " focus" : ""}" data-i="${r.i}" style="color:${r.color}" title="Follow in the live column">
      ${tankIcon(r.color)}
      <span class="num" style="color:var(--ink)">${r.big}<small>${r.unit}</small></span>
      <span class="name">${esc(r.name)}<span class="pips">${Array.from({ length: S.maxHp }, (_, k) => `<i class="${k < (r.hp || 0) ? "on" : ""}"></i>`).join("")}</span></span>
      <span class="sub">${r.alive || S.mode === "showcase" || isV2() ? r.small : "out this round"}${r.sub ? " · " + esc(r.sub) : ""}</span>
    </li>`).join("");
}

// ------------------------------------------------------------------ shell flight

// The next second of a shell's flight under the physics' own rule: step at the physics rate,
// reflect the axis whose wall cell was entered (both at a corner), stop where the shell dies.
function shellPath(sh) {
  let [x, y] = sh.pos, [vx, vy] = sh.vel, bounces = sh.bounces || 0;
  const hz = S.physHz, pts = [[x, y]], dt = 1 / hz;
  for (let k = 0; k < hz; k++) {
    const nx = x + vx * dt, ny = y + vy * dt;
    if (!isWall(nx, ny)) { x = nx; y = ny; continue; }
    if (++bounces > S.maxBounces) break;                    // one contact too many: shell gone
    const wx = isWall(nx, y), wy = isWall(x, ny), corner = !wx && !wy;
    if (wx || corner) vx = -vx;
    if (wy || corner) vy = -vy;
    pts.push([x, y]);
  }
  pts.push([x, y]);
  return pts;
}

function drawShellPaths(f) {                 // faint dotted lines in the shooter's colour
  const c = cell();
  ctx.save();
  ctx.globalAlpha = 0.55; ctx.lineWidth = Math.max(2, c * 0.045); ctx.lineCap = "round";
  ctx.setLineDash([0.5, Math.max(5, c * 0.13)]);
  for (const sh of f.shells) {
    if (!sh.vel) continue;
    ctx.strokeStyle = tankColor(f, sh.owner);
    ctx.beginPath();
    shellPath(sh).forEach(([x, y], k) => {
      const [px, py] = toPx(x, y);
      if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py);
    });
    ctx.stroke();
  }
  ctx.restore();
}

// ------------------------------------------------------------------ rendering
function drawWalls() {
  const c = cell();
  ctx.fillStyle = "#f1f3f5";                                   // true physical footprint
  for (let ix = 0; ix < G; ix++) for (let iy = 0; iy < G; iy++) {
    if (S.walls[ix][iy] !== 1) continue;
    const [px, py] = toPx(ix, iy + 1);
    ctx.fillRect(px, py, c + 0.5, c + 0.5);
  }
  ctx.strokeStyle = "#2f3337";
  ctx.lineWidth = Math.max(3, c * 0.2);
  ctx.lineCap = "round";
  const posts = [];
  ctx.beginPath();
  for (let ix = 0; ix < G; ix++) for (let iy = 0; iy < G; iy++) {
    if (S.walls[ix][iy] !== 1) continue;
    const [x0, y0] = toPx(ix + 0.5, iy + 0.5);
    let linked = false;
    if (ix + 1 < G && S.walls[ix + 1][iy] === 1) { const [x1, y1] = toPx(ix + 1.5, iy + 0.5); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); linked = true; }
    if (iy + 1 < G && S.walls[ix][iy + 1] === 1) { const [x1, y1] = toPx(ix + 0.5, iy + 1.5); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); linked = true; }
    const left = ix > 0 && S.walls[ix - 1][iy] === 1, down = iy > 0 && S.walls[ix][iy - 1] === 1;
    if (!linked && !left && !down) posts.push([x0, y0]);
  }
  ctx.stroke();
  ctx.fillStyle = "#2f3337";                                   // isolated pillars: solid posts
  for (const [x0, y0] of posts) {
    ctx.beginPath(); ctx.roundRect(x0 - c * 0.24, y0 - c * 0.24, c * 0.48, c * 0.48, c * 0.08); ctx.fill();
  }
}

function drawZone(f) {
  if (f.zone >= G / 2 - 1e-3) return;
  const lo = G / 2 - f.zone, hi = G / 2 + f.zone;
  const [x0, y0] = toPx(lo, hi), [x1, y1] = toPx(hi, lo);
  ctx.fillStyle = "rgba(197, 48, 48, 0.08)";
  ctx.beginPath(); ctx.rect(0, 0, ctx.canvas.width, ctx.canvas.height); ctx.rect(x1, y0, x0 - x1, y1 - y0); ctx.fill("evenodd");
  ctx.setLineDash([10, 8]); ctx.strokeStyle = "rgba(197, 48, 48, 0.7)"; ctx.lineWidth = 2;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([]);
}

function drawFog(me) {
  const c = cell();
  ctx.fillStyle = "rgba(240, 242, 245, 0.82)";
  for (let ix = 0; ix < G; ix++) for (let iy = 0; iy < G; iy++) {
    if (S.walls[ix][iy] === 1) continue;
    const n = Math.ceil(Math.hypot(ix + 0.5 - me.pos[0], iy + 0.5 - me.pos[1]) / 0.25);
    let seen = true;
    for (let k = 1; k < n && seen; k++) {
      if (isWall(me.pos[0] + (ix + 0.5 - me.pos[0]) * k / n, me.pos[1] + (iy + 0.5 - me.pos[1]) * k / n)) seen = false;
    }
    if (!seen) { const [px, py] = toPx(ix, iy + 1); ctx.fillRect(px, py, c + 0.5, c + 0.5); }
  }
}

function drawTank(t, color) {
  const c = cell(), r = S.radius * c;
  const [x, y] = toPx(t.pos[0], t.pos[1]);
  ctx.save(); ctx.translate(x, y);
  if (!t.alive) {
    ctx.strokeStyle = "#9aa1a9"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(-r * 0.7, -r * 0.7); ctx.lineTo(r * 0.7, r * 0.7);
    ctx.moveTo(r * 0.7, -r * 0.7); ctx.lineTo(-r * 0.7, r * 0.7); ctx.stroke(); ctx.restore();
    if (t.respawn != null) {                      // deathmatch: countdown over the wreck
      ctx.font = `700 ${Math.max(11, c * 0.28)}px Outfit, sans-serif`;
      ctx.textAlign = "center"; ctx.fillStyle = "#9aa1a9";
      ctx.fillText(`${Math.ceil(t.respawn)}`, x, y - r * 1.25);
    }
    return;
  }
  ctx.rotate(-t.heading);
  ctx.fillStyle = "#2f3337";
  ctx.fillRect(-r * 1.05, -r * 1.0, r * 2.1, r * 0.42);
  ctx.fillRect(-r * 1.05, r * 0.58, r * 2.1, r * 0.42);
  ctx.fillStyle = color;
  ctx.beginPath(); ctx.roundRect(-r * 0.92, -r * 0.66, r * 1.84, r * 1.32, r * 0.22); ctx.fill();
  ctx.restore();
  ctx.save(); ctx.translate(x, y); ctx.rotate(-t.turret);
  ctx.fillStyle = "#2f3337";
  ctx.beginPath(); ctx.roundRect(0, -r * 0.13, r * 1.45, r * 0.26, r * 0.1); ctx.fill();
  ctx.beginPath(); ctx.arc(0, 0, r * 0.46, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = color; ctx.beginPath(); ctx.arc(0, 0, r * 0.32, 0, Math.PI * 2); ctx.fill();
  ctx.restore();
  drawBadges(t, x, y, r);                       // arena2.js: weapon, shield, buffs (Arena v2)
  // health bar: one segment per HP above the tank, coloured by remaining HP
  const n = S.maxHp, segW = r * 0.72, gap = r * 0.1, barY = y - r * 1.75, barH = Math.max(4, c * 0.09);
  const left = x - (n * segW + (n - 1) * gap) / 2;
  for (let k = 0; k < n; k++) {
    ctx.fillStyle = k < t.hp ? hpColor(t.hp) : "#e3e6ea";
    ctx.beginPath(); ctx.roundRect(left + k * (segW + gap), barY, segW, barH, barH / 2); ctx.fill();
  }
  if (t.name) {
    ctx.font = `600 ${Math.max(12, c * 0.3)}px Outfit, sans-serif`;
    ctx.textAlign = "center"; ctx.fillStyle = color;
    ctx.fillText(t.name, x, barY - c * 0.12);
  }
}

function drawSpawns(f, now) {                  // a ring in the tank's colour where it respawns
  const c = cell(), r = S.radius * c;
  S.spawns = S.spawns.filter((sp) => now - sp.t0 < SPAWN_MS);
  for (const sp of S.spawns) {
    const tk = f.tanks[sp.i];
    if (!tk || now < sp.t0) continue;
    const [x, y] = toPx(tk.pos[0], tk.pos[1]);
    const p = (now - sp.t0) / SPAWN_MS;
    ctx.globalAlpha = 1 - p;
    ctx.strokeStyle = tankColor(f, sp.i);
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(x, y, r * (2.6 - 1.4 * p), 0, Math.PI * 2); ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

function drawHits(f, now) {
  const c = cell(), r = S.radius * c;
  S.hits = S.hits.filter((h) => now - h.t0 < HIT_MS);
  for (const h of S.hits) {
    const tk = f.tanks[h.i];
    if (!tk || now < h.t0) continue;
    const [x, y] = toPx(tk.pos[0], tk.pos[1]);
    const p = (now - h.t0) / HIT_MS;                       // 0 -> 1
    ctx.strokeStyle = `rgba(197, 48, 48, ${1 - p})`;
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(x, y, r * (1.1 + 1.6 * p), 0, Math.PI * 2); ctx.stroke();
    if (p < 0.3) { ctx.fillStyle = `rgba(197, 48, 48, ${0.35 * (1 - p / 0.3)})`; ctx.beginPath(); ctx.arc(x, y, r * 1.1, 0, Math.PI * 2); ctx.fill(); }
    ctx.font = `800 ${Math.max(14, c * 0.38)}px Outfit, sans-serif`;
    ctx.textAlign = "center"; ctx.fillStyle = `rgba(197, 48, 48, ${1 - p})`;
    ctx.fillText(h.killed ? "KO" : `−${h.dmg}`, x + r * 1.6, y - r * (1.2 + 1.4 * p));
  }
}

function drawShells(f) {
  ctx.fillStyle = "#1f2328";
  for (const s of f.shells) {
    const [sx, sy] = toPx(s.pos[0], s.pos[1]);
    ctx.beginPath(); ctx.arc(sx, sy, Math.max(3, cell() * 0.09), 0, Math.PI * 2); ctx.fill();
  }
}

function drawFocus(f) {                        // a thin ring on the live column's tank
  const t = S.focus == null ? null : f.tanks[S.focus];
  if (!t || !t.alive || !liveOn()) return;
  const [x, y] = toPx(t.pos[0], t.pos[1]);
  ctx.save();
  ctx.strokeStyle = tankColor(f, S.focus); ctx.globalAlpha = 0.75; ctx.lineWidth = 2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.arc(x, y, S.radius * cell() * 2.1, 0, Math.PI * 2); ctx.stroke();
  ctx.restore();
}

// The arena stays clean (walls, shells, tanks, names, HP); what the tanks think is drawn in the
// live column (live.js), shell paths only when asked for.
function draw() {
  if (MapEditor.active) { MapEditor.draw(); return; }  // editor.js: drawing a map
  if (!S.walls || !S.buf.length) return;
  const now = performance.now(), v = sampleView(now), f = v.f;   // smooth motion (motion.js)
  S.view = v;
  useView(arenaView());
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  drawZone(f);
  drawWalls();
  const fog = S.mode === "play" && S.rules === "classic" && $("ov-fog").checked;  // classic only
  if (fog) drawFog(f.tanks[0]);
  drawArena2(f, now);                           // arena2.js: power-ups, mines, lasers, missiles
  drawShells(f);
  if (!fog) drawFocus(f);
  f.tanks.forEach((t, i) => {
    if (!(fog && i > 0 && !f.visible)) drawTank(t, tankColor(f, i));
  });
  drawSpawns(f, now);
  drawHits(f, now);
  drawLive(v, now);                             // live.js: the lens and the panels
}

function frameLoop() {            // 60 fps: motion is blended between the 15 Hz server frames
  draw();
  requestAnimationFrame(frameLoop);
}
requestAnimationFrame(frameLoop);

// ------------------------------------------------------------------ wiring
const CONTROL_KEYS = ["w", "a", "s", "d", " ", "arrowup", "arrowdown", "arrowleft", "arrowright"];
window.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (S.mode === "play" && [" ", "arrowup", "arrowdown", "arrowleft", "arrowright"].includes(k)) e.preventDefault();
  const fresh = !S.keys.has(k);
  S.keys.add(k);
  if (fresh && S.mode === "play" && CONTROL_KEYS.includes(k)) sendInput();  // don't wait for the 15 Hz send
});
window.addEventListener("keyup", (e) => {
  const k = e.key.toLowerCase();
  S.keys.delete(k);
  if (S.mode === "play" && CONTROL_KEYS.includes(k)) sendInput();
});
canvas.addEventListener("mousemove", (e) => {
  if (!S.frame || S.mode !== "play") return;
  const [wx, wy] = worldAt(e), me = S.frame.tanks[0];
  S.aim = Math.atan2(wy - me.pos[1], wx - me.pos[0]);
});
canvas.addEventListener("click", (e) => {      // watching: click a tank to follow it
  if (S.mode === "play" || !S.view || MapEditor.active) return;
  const [wx, wy] = worldAt(e);
  let best = -1, gap = 1.0;
  S.view.f.tanks.forEach((t, i) => {
    const d = Math.hypot(t.pos[0] - wx, t.pos[1] - wy);
    if (d < gap) { gap = d; best = i; }
  });
  if (best >= 0) selectTank(best);
});
$("board").addEventListener("click", (e) => {
  const slot = e.target.closest("li[data-i]");
  if (slot) selectTank(Number(slot.dataset.i));
});
canvas.addEventListener("mousedown", () => {
  if (MapEditor.active) return;
  S.firing = true; if (S.mode === "play") sendInput();
});
window.addEventListener("mouseup", () => { S.firing = false; });
document.querySelectorAll(".seg-btn[data-mode]").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".seg-btn[data-mode]").forEach((b) => {
    b.classList.toggle("active", b === btn); b.setAttribute("aria-checked", String(b === btn));
  });
  S.mode = btn.dataset.mode;
  $("mode-help").textContent = HELP[S.mode];
  $("pick-title").textContent = { showcase: "Contestants", watch: "Blue vs red", play: "Your opponent" }[S.mode];
  $("opts-showcase").classList.toggle("hidden", S.mode !== "showcase");
  $("opts-play").classList.toggle("hidden", S.mode !== "play");
  defaultPicks(); renderPicker();
}));
$("start").addEventListener("click", start);
function sidePanel(btn, cls) {                 // "Controls" and "Live" hide the side columns
  const layout = document.querySelector(".layout");
  layout.classList.toggle(cls);
  btn.setAttribute("aria-expanded", String(!layout.classList.contains(cls)));
}
$("menu-btn").addEventListener("click", () => sidePanel($("menu-btn"), "no-drawer"));
$("live-btn").addEventListener("click", () => {
  sidePanel($("live-btn"), "no-live");         // the server rehearses only while it is shown
  if (S.ws && S.ws.readyState === WebSocket.OPEN) S.ws.send(JSON.stringify({ type: "overlay", rehearse: liveOn() }));
});
MapEditor.init();
loadAgents();
