// AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
// later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
// Map editor: draw your own arena on the main canvas, then play any mode on it.
// The server decides the size and whether the map must be 180-degree symmetric for the picked
// agents (/api/map_rules) and checks every drawn map (/api/map_check, again at match start).
// Uses game.js's globals ($, S, canvas) only inside functions, so it can load first.
"use strict";

const MapEditor = (() => {
  const STORE = "carom.map";
  const E = {
    active: false, use: false,                 // editing now; play on the drawn map
    size: 0, grid: null, symmetric: true,      // the drawing (grid[ix][iy], 1 = wall)
    tool: 1, mirror: true, undo: [],
    stroke: null, hover: null,                 // paint value while dragging; cell under the mouse
    rules: null, check: null, checkTimer: null,  // server: {size, symmetric}; {ok, problems}
  };
  const blank = (n) => Array.from({ length: n }, (_, ix) =>
    Array.from({ length: n }, (_, iy) => (ix === 0 || iy === 0 || ix === n - 1 || iy === n - 1 ? 1 : 0)));
  const encode = (g) => g.map((col) => col.join("")).join("");
  const decode = (text, n) => Array.from({ length: n }, (_, ix) =>
    Array.from({ length: n }, (_, iy) => Number(text[ix * n + iy])));
  const isBorder = (ix, iy) => ix === 0 || iy === 0 || ix === E.size - 1 || iy === E.size - 1;
  const picks = () => S.picks.join(",");

  // ---------------------------------------------------------------- server
  async function fetchRules() {
    if (!S.picks.length) return null;
    const r = await fetch(`/api/map_rules?agents=${encodeURIComponent(picks())}`);
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail || "these agents can't share a match");
    return body;
  }
  function scheduleCheck() {
    clearTimeout(E.checkTimer);
    E.checkTimer = setTimeout(runCheck, 250);
  }
  async function runCheck() {
    if (!E.grid || !S.picks.length) return;
    try {
      const r = await fetch("/api/map_check", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agents: S.picks, map: encode(E.grid) }),
      });
      const body = await r.json();
      E.check = r.ok ? body : { ok: false, problems: [body.detail || "check failed"] };
    } catch (err) {
      E.check = { ok: false, problems: ["server unreachable"] };
    }
    renderStatus();
  }

  // ---------------------------------------------------------------- drawing state
  function setGrid(grid, keepUndo = false) {
    if (!keepUndo) E.undo = [];
    E.grid = grid; E.size = grid.length; E.check = null;
    try { localStorage.setItem(STORE, JSON.stringify({ size: E.size, map: encode(grid) })); } catch (err) { /* private mode */ }
    renderThumb(); scheduleCheck();
  }
  function paint(ix, iy, v) {
    if (ix < 0 || iy < 0 || ix >= E.size || iy >= E.size || isBorder(ix, iy)) return;
    E.grid[ix][iy] = v;
    if (E.mirror) E.grid[E.size - 1 - ix][E.size - 1 - iy] = v;
  }
  function line(a, b, v) {                     // every cell between two mouse samples
    let [x0, y0] = a; const [x1, y1] = b;
    const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    let err = dx + dy;
    for (;;) {
      paint(x0, y0, v);
      if (x0 === x1 && y0 === y1) return;
      const e2 = 2 * err;
      if (e2 >= dy) { err += dy; x0 += sx; }
      if (e2 <= dx) { err += dx; y0 += sy; }
    }
  }
  function cellAt(e) {                         // mouse -> grid cell (world y points up)
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width, py = (e.clientY - rect.top) / rect.height;
    return [Math.floor(px * E.size), E.size - 1 - Math.floor(py * E.size)];
  }

  // ---------------------------------------------------------------- rendering
  function draw() {
    const c2 = canvas.getContext("2d"), W = canvas.width, c = W / E.size;
    c2.fillStyle = "#ffffff"; c2.fillRect(0, 0, W, W);
    c2.strokeStyle = "#eef0f3"; c2.lineWidth = 1; c2.beginPath();
    for (let k = 1; k < E.size; k++) { c2.moveTo(k * c, 0); c2.lineTo(k * c, W); c2.moveTo(0, k * c); c2.lineTo(W, k * c); }
    c2.stroke();
    for (let ix = 0; ix < E.size; ix++) for (let iy = 0; iy < E.size; iy++) {
      if (E.grid[ix][iy] !== 1) continue;
      c2.fillStyle = isBorder(ix, iy) ? "#8a9097" : "#2f3337";
      c2.fillRect(ix * c + 1, (E.size - 1 - iy) * c + 1, c - 2, c - 2);
    }
    if (E.hover) {                             // the cell under the mouse and its mirror image
      const cells = [E.hover];
      if (E.mirror) cells.push([E.size - 1 - E.hover[0], E.size - 1 - E.hover[1]]);
      c2.strokeStyle = E.tool === 1 ? "#2b6cb0" : "#c53030"; c2.lineWidth = 2;
      for (const [ix, iy] of cells) c2.strokeRect(ix * c + 1, (E.size - 1 - iy) * c + 1, c - 2, c - 2);
    }
    if (E.mirror) {                            // the centre the mirror turns about
      c2.fillStyle = "#c53030"; c2.beginPath(); c2.arc(W / 2, W / 2, Math.max(3, c * 0.12), 0, 2 * Math.PI); c2.fill();
    }
  }
  function renderThumb() {
    const t = $("map-thumb"); if (!t) return;
    const c2 = t.getContext("2d"), W = t.width;
    c2.fillStyle = "#ffffff"; c2.fillRect(0, 0, W, W);
    if (!E.grid) return;
    const c = W / E.size;
    c2.fillStyle = "#2f3337";
    for (let ix = 0; ix < E.size; ix++) for (let iy = 0; iy < E.size; iy++)
      if (E.grid[ix][iy] === 1) c2.fillRect(ix * c, (E.size - 1 - iy) * c, Math.ceil(c), Math.ceil(c));
  }
  function problems() {
    if (!E.grid) return ["no map drawn yet"];
    if (E.rules && E.rules.size !== E.size)
      return [`these agents play ${E.rules.size} m maps; this map is ${E.size} m. Draw a new one`];
    return E.check ? E.check.problems : [];
  }
  function renderStatus() {
    const list = problems(), ok = E.grid && E.check && E.check.ok && !list.length;
    const text = !E.grid ? "No map drawn yet."
      : ok ? `${E.size} × ${E.size} m · ready to play`
      : E.check || list.length ? list.join(" · ") : "checking…";
    for (const id of ["map-status", "ed-status"]) {
      const el = $(id); if (!el) continue;
      el.textContent = text; el.classList.toggle("bad", Boolean(E.grid) && !ok && list.length > 0);
    }
    $("map-mine").disabled = !E.grid;
  }

  // ---------------------------------------------------------------- open / close
  async function open() {
    try { E.rules = await fetchRules(); } catch (err) { $("status").textContent = err.message; return; }
    if (!E.rules) { $("status").textContent = "pick the agents first: they decide the map size"; return; }
    if (S.ws) { S.ws.close(); S.ws = null; }   // editing stops the match on screen
    clearInterval(S.sendTimer);
    E.symmetric = E.rules.symmetric;
    if (!E.grid || E.grid.length !== E.rules.size) setGrid(blank(E.rules.size));
    E.mirror = E.symmetric || E.mirror;
    $("ed-mirror").checked = E.mirror; $("ed-mirror").disabled = E.symmetric;
    $("ed-mirror-hint").textContent = E.symmetric
      ? "Duels under these rules spawn the two tanks mirror-image, so the map stays symmetric."
      : "Arena v2 spawns anywhere: mirroring is optional.";
    E.active = true;
    document.querySelector(".arena-wrap").classList.add("editing");
    $("editor-bar").classList.remove("hidden");
    selectUse(true); scheduleCheck(); renderStatus();
  }
  function close() {
    E.active = false; E.stroke = null; E.hover = null;
    document.querySelector(".arena-wrap").classList.remove("editing");
    $("editor-bar").classList.add("hidden");
    if (E.grid) draw();                        // the arena keeps showing the map until Start
  }
  function selectUse(mine) {
    E.use = mine && Boolean(E.grid);
    $("map-random").classList.toggle("active", !E.use); $("map-mine").classList.toggle("active", E.use);
    $("map-random").setAttribute("aria-checked", String(!E.use)); $("map-mine").setAttribute("aria-checked", String(E.use));
  }

  // ---------------------------------------------------------------- file I/O
  function save() {
    const blob = new Blob([JSON.stringify({ size: E.size, symmetric: E.mirror, map: encode(E.grid) }, null, 1)],
                          { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = `carom-map-${E.size}m.json`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  async function load(file) {
    try {
      const text = await file.text();
      let map = text.trim(), size = Math.round(Math.sqrt(map.length));
      if (map.startsWith("{")) { const j = JSON.parse(map); map = String(j.map || ""); size = Number(j.size); }
      if (!/^[01]+$/.test(map) || map.length !== size * size) throw new Error("not a Carom map file");
      if (E.rules && size !== E.rules.size) throw new Error(`that map is ${size} m; these agents play ${E.rules.size} m maps`);
      E.undo.push(E.grid.map((col) => col.slice()));
      setGrid(decode(map, size), true);
    } catch (err) {
      $("ed-status").textContent = `couldn't load: ${err.message}`; $("ed-status").classList.add("bad");
    }
  }

  // ---------------------------------------------------------------- wiring
  function init() {
    try {
      // A map saved before the rename sits under the old key.
      const saved = JSON.parse(localStorage.getItem(STORE) || localStorage.getItem("tankleague.map") || "null");
      if (saved && /^[01]+$/.test(saved.map) && saved.map.length === saved.size * saved.size)
        setGrid(decode(saved.map, saved.size));
    } catch (err) { /* no saved map */ }
    $("map-edit").addEventListener("click", open);
    $("map-random").addEventListener("click", () => selectUse(false));
    $("map-mine").addEventListener("click", () => selectUse(true));
    $("ed-done").addEventListener("click", close);
    document.querySelectorAll("[data-tool]").forEach((b) => b.addEventListener("click", () => {
      E.tool = Number(b.dataset.tool);
      document.querySelectorAll("[data-tool]").forEach((x) => x.classList.toggle("active", x === b));
    }));
    $("ed-mirror").addEventListener("change", (e) => { E.mirror = e.target.checked; });
    $("ed-undo").addEventListener("click", () => { if (E.undo.length) setGrid(E.undo.pop(), true); });
    $("ed-clear").addEventListener("click", () => { E.undo.push(E.grid); setGrid(blank(E.size), true); });
    $("ed-sample").addEventListener("click", async () => {
      const r = await fetch(`/api/map_sample?agents=${encodeURIComponent(picks())}`);
      if (!r.ok) return;
      const body = await r.json();
      E.undo.push(E.grid); setGrid(decode(body.map, body.size), true);
    });
    $("ed-save").addEventListener("click", save);
    $("ed-load").addEventListener("click", () => $("ed-file").click());
    $("ed-file").addEventListener("change", (e) => { if (e.target.files[0]) load(e.target.files[0]); e.target.value = ""; });
    canvas.addEventListener("contextmenu", (e) => { if (E.active) e.preventDefault(); });
    canvas.addEventListener("pointerdown", (e) => {
      if (!E.active) return;
      e.preventDefault();
      canvas.setPointerCapture(e.pointerId);
      E.undo.push(E.grid.map((col) => col.slice()));
      if (E.undo.length > 60) E.undo.shift();
      E.stroke = { v: e.button === 2 ? 0 : E.tool, last: cellAt(e) };
      paint(...E.stroke.last, E.stroke.v);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!E.active) return;
      const cell = cellAt(e);
      E.hover = cell;
      if (E.stroke) { line(E.stroke.last, cell, E.stroke.v); E.stroke.last = cell; }
    });
    canvas.addEventListener("pointerleave", () => { E.hover = null; });
    window.addEventListener("pointerup", () => {
      if (!E.stroke) return;
      E.stroke = null; setGrid(E.grid, true);  // store, redraw the thumbnail, check
    });
    window.addEventListener("keydown", (e) => {
      if (!E.active) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); $("ed-undo").click(); }
      if (e.key === "Escape") close();
    });
    renderStatus();
  }

  // game.js: the picked agents changed (the map size or the symmetry rule may have too)
  async function picksChanged() {
    try { E.rules = await fetchRules(); } catch (err) { E.rules = null; }
    if (E.grid) scheduleCheck();
    renderStatus();
  }

  // game.js start(): null = a random map; the map string; false = can't start (status says why)
  function forStart() {
    if (E.active) close();
    if (!E.use) return null;
    const list = problems();
    if (!E.grid || !E.check || !E.check.ok || list.length) {
      $("status").textContent = `your map: ${list.join(" · ") || "still being checked, try again"}`;
      return false;
    }
    return encode(E.grid);
  }

  return {
    get active() { return E.active; },
    init, draw, open, close, picksChanged, forStart,
  };
})();
