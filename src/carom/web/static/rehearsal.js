// AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
// Dodge rehearsal paths for the live column's lens. For each tank under fire the server rolls
// out the nine moves it could hold for the next 1.5 s (forward / no drive / back x left / no
// turn / right) with the arena's own physics, against the shells already in the air. Green: no
// shell hits it. Red: hit, with a cross where the shell lands. The solid line and the ring are
// the move it pressed. A frame's rehearsal was computed at the frame before it, so it belongs to
// the stretch the canvas is blending (sampleView's `b`). Globals come from game.js / motion.js.
"use strict";

const pressedMove = (plan) => plan.moves.find((m) => m.keys[0] === plan.pressed[0] && m.keys[1] === plan.pressed[1]);
const planOf = (v, i) => ((v && v.b && v.b.rehearsal) || []).find((p) => p.tank === i) || null;

function drawPlanPaths(plan, tank) {
  if (!tank || !tank.alive) return;
  const c = cell(), chosen = pressedMove(plan);
  ctx.save();
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.setLineDash([Math.max(4, c * 0.1), Math.max(4, c * 0.09)]);
  for (const m of plan.moves) if (m !== chosen) strokeMove(m, Math.max(1.5, c * 0.03), 0.6);
  ctx.setLineDash([]);
  if (chosen) {
    strokeMove(chosen, Math.max(6, c * 0.11), 0.9, "#ffffff");   // halo: readable over walls
    strokeMove(chosen, Math.max(3, c * 0.055), 1);
    const [x, y] = toPx(tank.pos[0], tank.pos[1]);                // the outcome of its choice
    ctx.globalAlpha = 0.9;
    ctx.strokeStyle = chosen.hit == null ? WIN_COLOR : LOSE_COLOR;
    ctx.lineWidth = Math.max(2.5, c * 0.045);
    ctx.beginPath(); ctx.arc(x, y, S.radius * c * 1.45, 0, Math.PI * 2); ctx.stroke();
    ctx.globalAlpha = 1;
  }
  ctx.restore();
}

function strokeMove(m, width, alpha, color) {
  const hit = m.hit != null;
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color || (hit ? LOSE_COLOR : WIN_COLOR);
  ctx.lineWidth = width;
  ctx.beginPath();
  m.path.forEach(([x, y], k) => {
    const [px, py] = toPx(x, y);
    if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py);
  });
  if (hit) {                                     // a cross where the shell lands
    const [px, py] = toPx(...m.path[m.path.length - 1]), s = Math.max(3, cell() * 0.06) + width / 2;
    ctx.moveTo(px - s, py - s); ctx.lineTo(px + s, py + s);
    ctx.moveTo(px + s, py - s); ctx.lineTo(px - s, py + s);
  }
  ctx.stroke();
  ctx.globalAlpha = 1;
}
