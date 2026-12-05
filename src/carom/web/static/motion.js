// AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
// Smooth motion: the canvas redraws 60 times a second but the server sends 15 frames, so the
// arena is drawn a moment in the past, between the two frames around that moment. Tanks glide
// between frames; shells replay their flight with the arena's own wall rule (bounces stay on
// the wall); anything discrete (HP, deaths, respawns) lands exactly when its frame is shown.
// Shared globals (S, isWall) come from game.js, which loads after this file.
"use strict";

const KEEP_FRAMES = 8;

function motionReset() {
  S.buf = []; S.seg = null;
}

function motionPush(f, now) {
  const last = S.buf[S.buf.length - 1];
  if (last) S.gap += 0.1 * (Math.min(250, now - last.at) - S.gap);  // smoothed frame gap (ms)
  S.buf.push({ f, at: now });
  if (S.buf.length > KEEP_FRAMES) S.buf.shift();
}

// How far behind the newest frame the canvas runs: one frame gap plus slack for a late frame
// (less slack while you play, where every millisecond of delay is felt).
const renderDelay = () => S.gap * (S.mode === "play" ? 1.15 : 1.5);

// The arena at time `now - renderDelay()`: { f: blended frame, b: the newer frame (it carries
// the rehearsal computed at the older one), alpha }. b is null when holding the newest frame.
function sampleView(now) {
  const buf = S.buf;
  if (!buf.length) return null;
  const rt = now - renderDelay();
  let i = buf.length - 1;
  while (i > 0 && buf[i].at > rt) i--;
  const a = buf[i], b = buf[i + 1];
  if (!b) return { f: a.f, b: null, alpha: 1 };
  const alpha = Math.max(0, Math.min(1, (rt - a.at) / Math.max(1, b.at - a.at)));
  return { f: blendFrames(a.f, b.f, alpha), b: b.f, alpha };
}

const mix = (p, q, u) => p + (q - p) * u;
const mixAngle = (p, q, u) => p + Math.atan2(Math.sin(q - p), Math.cos(q - p)) * u;

function blendFrames(a, b, u) {
  const tanks = b.tanks.map((tb, i) => {
    const ta = a.tanks[i];
    if (!ta || !ta.alive) return ta || tb;            // a wreck stays put; a respawn pops in
    return { ...ta, pos: [mix(ta.pos[0], tb.pos[0], u), mix(ta.pos[1], tb.pos[1], u)],
             heading: mixAngle(ta.heading, tb.heading, u), turret: mixAngle(ta.turret, tb.turret, u) };
  });
  const out = { ...a, tanks, shells: blendShells(a, b, u) };
  if (b.missiles) {                                   // Arena v2: one missile / frag shell per owner
    out.missiles = blendByOwner(a.missiles, b.missiles, u);
    out.frags = blendByOwner(a.frags, b.frags, u);
    out.fragments = u < 0.5 ? a.fragments : b.fragments;
  }
  return out;
}

// Things with at most one per owner glide between frames; one that appears or disappears
// does so half-way.
function blendByOwner(as, bs, u) {
  const old = new Map((as || []).map((x) => [x.owner, x])), out = [];
  for (const xb of bs || []) {
    const xa = old.get(xb.owner);
    old.delete(xb.owner);
    if (xa) out.push({ ...xb, pos: [mix(xa.pos[0], xb.pos[0], u), mix(xa.pos[1], xb.pos[1], u)] });
    else if (u >= 0.5) out.push(xb);
  }
  for (const xa of old.values()) if (u < 0.5) out.push(xa);
  return out;
}

function blendShells(a, b, u) {
  if (!S.seg || S.seg.a !== a || S.seg.b !== b) S.seg = { a, b, shells: shellSegments(a, b) };
  const out = [];
  for (const s of S.seg.shells) {
    if (u < s.from || u > s.to) continue;
    const p = s.at(u);
    if (p) out.push({ ...s.sh, pos: p });
  }
  return out;
}

// Each shell's flight between two frames, as a function of the blend fraction u in [0, 1].
function shellSegments(a, b) {
  const steps = Math.max(1, (b.t - a.t) * S.repeat);   // physics steps between the frames
  const old = new Map(a.shells.map((s) => [s.id, s]));
  const segs = [];
  for (const sb of b.shells) {
    const sa = old.get(sb.id);
    if (sa && (sb.age ?? 1) >= (sa.age ?? 0)) {          // the same shell, one frame on
      old.delete(sb.id);
      const pts = replay(sa, steps), end = pts[pts.length - 1];
      const exact = pts.length === steps + 1 && Math.hypot(end[0] - sb.pos[0], end[1] - sb.pos[1]) < 0.05;
      segs.push({ sh: sb, from: 0, to: 1, at: exact ? (u) => along(pts, u * steps)
        : (u) => [mix(sa.pos[0], sb.pos[0], u), mix(sa.pos[1], sb.pos[1], u)] });
    } else {                                              // fired since the older frame
      const lived = Math.min(steps, Math.round((sb.age ?? 0) * S.physHz));
      segs.push({ sh: sb, from: 1 - lived / steps, to: 1,
                  at: sb.bounces ? () => sb.pos : (u) => back(sb, (1 - u) * steps) });
    }
  }
  for (const sa of old.values()) {                        // gone by the newer frame: a hit or expiry
    const pts = replay(sa, steps);
    segs.push({ sh: sa, from: 0, to: 0.5, at: (u) => along(pts, u * steps) });
  }
  return segs;
}

// Positions after each physics step under the arena's wall rule (a shell that would enter a
// wall stays put and reflects the axis it entered by, both at a corner); stops when it dies.
function replay(sh, steps) {
  let [x, y] = sh.pos, [vx, vy] = sh.vel, bounces = sh.bounces || 0;
  const dt = 1 / S.physHz, pts = [[x, y]];
  for (let k = 0; k < steps; k++) {
    const nx = x + vx * dt, ny = y + vy * dt;
    if (!isWall(nx, ny)) { x = nx; y = ny; }
    else {
      if (++bounces > S.maxBounces) break;
      const wx = isWall(nx, y), wy = isWall(x, ny), corner = !wx && !wy;
      if (wx || corner) vx = -vx;
      if (wy || corner) vy = -vy;
    }
    pts.push([x, y]);
  }
  return pts;
}

function along(pts, x) {                                  // null past the end of the flight
  const k = Math.floor(x);
  if (k >= pts.length - 1) return x > pts.length - 1 ? null : pts[pts.length - 1];
  const p = pts[k], q = pts[k + 1], u = x - k;
  return [mix(p[0], q[0], u), mix(p[1], q[1], u)];
}

const back = (sh, n) => [sh.pos[0] - sh.vel[0] * n / S.physHz, sh.pos[1] - sh.vel[1] * n / S.physHz];
