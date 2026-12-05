// AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
// Arena v2 on the canvas: power-ups lying on the field, homing missiles with a short trail,
// fragmentation shells and their fragments, mines (dim until armed, then pulsing), laser
// beams that fade over 0.3 s, and badges on each tank for its weapon, shield and buffs.
// Icons are our own simple shapes in the app's palette. Globals (S, ctx, cell, toPx,
// tankColor) come from game.js, which loads after this file.
"use strict";

const ITEM_COLORS = {
  shield: "#0f766e", rapid: "#b7791f", triple: "#6b46c1", laser: "#c53030",
  homing: "#c05621", frag: "#be185d", mine: "#2f3337",
};
const LASER_MS = 300;                       // a beam fades out over this long
const ITEM_BLINK_S = 3;                     // a power-up blinks in its last seconds
const A2 = { beams: new Map() };            // beam key -> when it was first drawn

// One icon centred on (x, y) px with half-size s, stroked and filled in `color`.
function itemIcon(type, x, y, s, color) {
  ctx.save();
  ctx.translate(x, y);
  ctx.strokeStyle = color; ctx.fillStyle = color;
  ctx.lineWidth = Math.max(1.5, s * 0.22); ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath();
  if (type === "shield") {                  // a crest
    ctx.moveTo(-0.75 * s, -0.7 * s); ctx.lineTo(0.75 * s, -0.7 * s); ctx.lineTo(0.75 * s, 0.05 * s);
    ctx.quadraticCurveTo(0.6 * s, 0.65 * s, 0, s); ctx.quadraticCurveTo(-0.6 * s, 0.65 * s, -0.75 * s, 0.05 * s);
    ctx.closePath(); ctx.fill();
  } else if (type === "rapid") {            // two chevrons
    for (const dx of [-0.45, 0.25]) {
      ctx.moveTo((dx - 0.2) * s, -0.6 * s); ctx.lineTo((dx + 0.3) * s, 0); ctx.lineTo((dx - 0.2) * s, 0.6 * s);
    }
    ctx.stroke();
  } else if (type === "triple") {           // a three-shell fan
    for (const dy of [-0.65, 0, 0.65]) { ctx.moveTo(-0.75 * s, 0); ctx.lineTo(0.55 * s, dy * s); }
    ctx.stroke();
    for (const dy of [-0.65, 0, 0.65]) { ctx.beginPath(); ctx.arc(0.62 * s, dy * s, 0.2 * s, 0, 2 * Math.PI); ctx.fill(); }
  } else if (type === "laser") {            // a beam bouncing once
    ctx.moveTo(-0.85 * s, 0.55 * s); ctx.lineTo(0.15 * s, -0.6 * s); ctx.lineTo(0.85 * s, 0.35 * s);
    ctx.stroke();
    ctx.beginPath(); ctx.arc(-0.85 * s, 0.55 * s, 0.22 * s, 0, 2 * Math.PI); ctx.fill();
  } else if (type === "homing") {           // a target reticle
    ctx.arc(0, 0, 0.62 * s, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(-s, 0); ctx.lineTo(-0.3 * s, 0); ctx.moveTo(0.3 * s, 0); ctx.lineTo(s, 0);
    ctx.moveTo(0, -s); ctx.lineTo(0, -0.3 * s); ctx.moveTo(0, 0.3 * s); ctx.lineTo(0, s);
    ctx.stroke();
  } else if (type === "frag") {             // a burst
    for (let k = 0; k < 8; k++) {
      const a = k * Math.PI / 4;
      ctx.moveTo(0.3 * s * Math.cos(a), 0.3 * s * Math.sin(a)); ctx.lineTo(s * Math.cos(a), s * Math.sin(a));
    }
    ctx.stroke();
    ctx.beginPath(); ctx.arc(0, 0, 0.25 * s, 0, 2 * Math.PI); ctx.fill();
  } else if (type === "mine") {             // a disc with four studs
    ctx.arc(0, 0, 0.55 * s, 0, 2 * Math.PI); ctx.fill();
    for (let k = 0; k < 4; k++) {
      const a = k * Math.PI / 2;
      ctx.beginPath(); ctx.arc(0.82 * s * Math.cos(a), 0.82 * s * Math.sin(a), 0.18 * s, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.restore();
}

function drawItems(f, now) {                 // power-ups on the field: icon on a white tile
  const c = cell(), half = 0.38 * c;
  for (const it of f.items || []) {
    const [x, y] = toPx(it.pos[0], it.pos[1]);
    const color = ITEM_COLORS[it.type] || "#2f3337";
    ctx.save();
    if (it.left < ITEM_BLINK_S) ctx.globalAlpha = 0.45 + 0.55 * Math.abs(Math.sin(now / 160));
    ctx.fillStyle = "#ffffff"; ctx.strokeStyle = color; ctx.lineWidth = Math.max(1.5, c * 0.06);
    ctx.beginPath(); ctx.roundRect(x - half, y - half, 2 * half, 2 * half, half * 0.35); ctx.fill(); ctx.stroke();
    itemIcon(it.type, x, y, half * 0.62, color);
    ctx.restore();
  }
}

function drawMines(f, now) {
  const c = cell();
  for (const m of f.mines || []) {
    const [x, y] = toPx(m.pos[0], m.pos[1]);
    ctx.save();
    if (m.armed) {                           // a pulsing ring: anyone close sets it off
      const p = 0.5 + 0.5 * Math.sin(now / 140);
      ctx.strokeStyle = `rgba(197, 48, 48, ${0.35 + 0.45 * p})`; ctx.lineWidth = Math.max(1.5, c * 0.05);
      ctx.beginPath(); ctx.arc(x, y, c * (0.3 + 0.12 * p), 0, 2 * Math.PI); ctx.stroke();
    } else {
      ctx.globalAlpha = 0.35;                // still arming
    }
    itemIcon("mine", x, y, c * 0.2, tankColor(f, m.owner));
    ctx.restore();
  }
}

function drawLasers(f, now) {               // bright beams that fade out
  const seen = new Set();
  for (const b of f.lasers || []) {
    if (!b.path || b.path.length < 2) continue;
    const key = `${b.owner}:${b.path[0][0]},${b.path[0][1]}`;
    seen.add(key);
    if (!A2.beams.has(key)) A2.beams.set(key, now);
    const fade = 1 - (now - A2.beams.get(key)) / LASER_MS;
    if (fade <= 0) continue;
    const trace = () => {
      ctx.beginPath();
      b.path.forEach(([x, y], k) => { const [px, py] = toPx(x, y); if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
      ctx.stroke();
    };
    ctx.save();                              // a glow, a solid beam in the shooter's colour, a hot core
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.strokeStyle = tankColor(f, b.owner);
    ctx.globalAlpha = 0.3 * fade; ctx.lineWidth = Math.max(6, cell() * 0.3);
    trace();
    ctx.globalAlpha = fade; ctx.lineWidth = Math.max(2.5, cell() * 0.1);
    trace();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = Math.max(1, cell() * 0.03);
    trace();
    ctx.restore();
  }
  for (const key of A2.beams.keys()) if (!seen.has(key)) A2.beams.delete(key);
}

function drawMissiles(f) {                  // a capsule along its flight, with a fading trail
  const c = cell();
  for (const m of f.missiles || []) {
    const [x, y] = toPx(m.pos[0], m.pos[1]);
    const speed = Math.hypot(m.vel[0], m.vel[1]) || 1;
    const ux = m.vel[0] / speed, uy = -m.vel[1] / speed;     // canvas y points down
    ctx.save();
    for (let k = 0; k < 3; k++) {
      ctx.globalAlpha = 0.35 - 0.1 * k; ctx.strokeStyle = tankColor(f, m.owner);
      ctx.lineWidth = Math.max(2, c * (0.12 - 0.03 * k)); ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(x - ux * c * 0.25 * (k + 1), y - uy * c * 0.25 * (k + 1));
      ctx.lineTo(x - ux * c * 0.25 * (k + 2), y - uy * c * 0.25 * (k + 2)); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.translate(x, y); ctx.rotate(Math.atan2(uy, ux));
    ctx.fillStyle = "#1f2328";
    ctx.beginPath(); ctx.roundRect(-c * 0.2, -c * 0.08, c * 0.4, c * 0.16, c * 0.08); ctx.fill();
    ctx.fillStyle = tankColor(f, m.owner);
    ctx.beginPath(); ctx.arc(c * 0.14, 0, c * 0.06, 0, 2 * Math.PI); ctx.fill();
    ctx.restore();
  }
}

function drawFrags(f) {                     // a fused shell (the arc is the fuse) and its fragments
  const c = cell();
  for (const s of f.frags || []) {
    const [x, y] = toPx(s.pos[0], s.pos[1]);
    ctx.fillStyle = "#1f2328";
    ctx.beginPath(); ctx.arc(x, y, Math.max(4, c * 0.15), 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = tankColor(f, s.owner); ctx.lineWidth = Math.max(2, c * 0.06);
    ctx.beginPath(); ctx.arc(x, y, Math.max(6, c * 0.24), -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * Math.max(0, s.fuse) / 1.1); ctx.stroke();
  }
  ctx.fillStyle = "#1f2328";
  for (const p of f.fragments || []) {
    const [x, y] = toPx(p.pos[0], p.pos[1]);
    ctx.beginPath(); ctx.arc(x, y, Math.max(1.5, c * 0.05), 0, 2 * Math.PI); ctx.fill();
  }
}

function drawArena2(f, now) {               // everything Arena v2 adds, under the tanks
  if (!f.items) return;
  drawItems(f, now);
  drawMines(f, now);
  drawLasers(f, now);
  drawFrags(f);
  drawMissiles(f);
}

// Badges on a living tank: a ring while shielded, its weapon on a small disc, buff marks.
function drawBadges(t, x, y, r) {
  if (t.shield > 0) {
    ctx.save();
    ctx.strokeStyle = ITEM_COLORS.shield; ctx.globalAlpha = 0.8; ctx.lineWidth = Math.max(2, r * 0.22);
    ctx.beginPath(); ctx.arc(x, y, r * 1.6, 0, 2 * Math.PI); ctx.stroke();
    ctx.restore();
  }
  if (t.weapon) {
    const bx = x + r * 1.5, by = y + r * 1.25, br = Math.max(6, r * 0.75);
    ctx.fillStyle = "#ffffff"; ctx.strokeStyle = ITEM_COLORS[t.weapon]; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(bx, by, br, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    itemIcon(t.weapon, bx, by, br * 0.62, ITEM_COLORS[t.weapon]);
  }
  const buffs = ["rapid", "triple"].filter((b) => t[b] > 0);
  buffs.forEach((b, k) => itemIcon(b, x - r * 1.5, y + r * (1.0 + 0.95 * k), Math.max(4, r * 0.42), ITEM_COLORS[b]));
}
