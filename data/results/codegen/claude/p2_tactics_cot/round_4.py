# PLAN (behaviours and how they interact)
# 1. Memory: keep the wall grid; estimate enemy velocity from consecutive sightings;
#    remember the last seen enemy position (chase target) for ~6 s.
# 2. Aim: lead the target with the intercept quadratic. Predict this step's hull rotation
#    (acceleration-limited) and subtract it from the turret error. The turret command is
#    quantised (0.2 rad/step), so fire only when the turret can stay still and is within the
#    target's apparent size. Freeze the hull turn while a shot is about to go out.
# 3. Movement: candidate directions (16 world, 4 hull-relative, path target, stay). Each is
#    scored by forward-simulating my own hull controller (turn delay, acceleration) against
#    predicted shell paths (bounces included, own shells after their first bounce), plus
#    wall clearance, zone penalty and a turn-cost term. Combat adds range keeping (~4 m) and
#    strafing with random flips.
# 4. Pre-dodge: when the enemy turret is lined up on me, weight perpendicular motion more,
#    flip strafe direction more often and penalise standing still.
# 5. Hidden enemy: go to the zone centre when outside or late, else chase the last seen
#    position, else patrol, all via BFS.
# 6. The turret tracks the last known enemy position or the travel direction while searching.
# 7. A stuck detector triggers a short escape along the longest lidar beam.
# 8. Tweaks: less-smoothed enemy velocity (positions are exact), and a distance- and
#    speed-aware firing tolerance.

import math
import random

PI = math.pi
TWO_PI = 2 * math.pi


def wrap(a):
    return (a + PI) % TWO_PI - PI


class Controller:
    def __init__(self):
        self.walls = None
        self.free_cells = []
        self.prev_enemy = None
        self.ev = (0.0, 0.0)
        self.chase = None
        self.chase_t = -999
        self.prev_heading = None
        self.fields = {}
        self.patrol = None
        self.patrol_t = 0
        self.pos_hist = []
        self.escape = 0
        self.escape_ang = 0.0
        self.last_drive = 0
        self.strafe = random.choice((-1, 1))
        self.prev_idx = -1
        self.cands = [k * TWO_PI / 16 for k in range(16)]
        self.cc = [math.cos(a) for a in self.cands]
        self.cs = [math.sin(a) for a in self.cands]

    # ---------- grid helpers ----------
    def wall(self, ix, iy):
        if ix < 0 or iy < 0 or ix > 15 or iy > 15:
            return True
        return self.walls[ix][iy] == 1

    def free(self, x, y, r):
        x0 = int(math.floor(x - r)); x1 = int(math.floor(x + r))
        y0 = int(math.floor(y - r)); y1 = int(math.floor(y + r))
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                if self.wall(ix, iy):
                    cx = min(max(x, ix), ix + 1)
                    cy = min(max(y, iy), iy + 1)
                    if (cx - x) ** 2 + (cy - y) ** 2 < r * r:
                        return False
        return True

    def los(self, x0, y0, x1, y1):
        d = math.hypot(x1 - x0, y1 - y0)
        n = int(d / 0.1) + 1
        for i in range(1, n + 1):
            f = i / n
            if self.wall(int(math.floor(x0 + (x1 - x0) * f)),
                         int(math.floor(y0 + (y1 - y0) * f))):
                return False
        return True

    def nearest_free(self, x, y):
        cx, cy = int(math.floor(x)), int(math.floor(y))
        if not self.wall(cx, cy):
            return (cx, cy)
        for r in range(1, 6):
            best = None
            bd = 1e9
            for ix in range(cx - r, cx + r + 1):
                for iy in range(cy - r, cy + r + 1):
                    if not self.wall(ix, iy):
                        d = (ix + 0.5 - x) ** 2 + (iy + 0.5 - y) ** 2
                        if d < bd:
                            bd = d
                            best = (ix, iy)
            if best:
                return best
        return (8, 8)

    def get_field(self, cell):
        f = self.fields.get(cell)
        if f is not None:
            return f
        if len(self.fields) > 40:
            self.fields = {}
        dist = [-1] * 256
        dist[cell[0] * 16 + cell[1]] = 0
        q = [cell]
        qi = 0
        while qi < len(q):
            cx, cy = q[qi]
            qi += 1
            dd = dist[cx * 16 + cy]
            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if 0 <= nx < 16 and 0 <= ny < 16 and self.walls[nx][ny] != 1 and dist[nx * 16 + ny] < 0:
                    dist[nx * 16 + ny] = dd + 1
                    q.append((nx, ny))
        self.fields[cell] = dist
        return dist

    def waypoint(self, px, py, tx, ty):
        cell = self.nearest_free(tx, ty)
        field = self.get_field(cell)
        cx, cy = int(math.floor(px)), int(math.floor(py))
        if self.wall(cx, cy):
            cx, cy = self.nearest_free(px, py)
        dcur = field[cx * 16 + cy]
        if dcur <= 0:
            return (tx, ty)
        best = None
        cur = (cx, cy)
        for i in range(8):
            dc = field[cur[0] * 16 + cur[1]]
            if dc == 0:
                break
            nb = None
            for nx, ny in ((cur[0] + 1, cur[1]), (cur[0] - 1, cur[1]),
                           (cur[0], cur[1] + 1), (cur[0], cur[1] - 1)):
                if 0 <= nx < 16 and 0 <= ny < 16:
                    dn = field[nx * 16 + ny]
                    if 0 <= dn < dc:
                        nb = (nx, ny)
                        break
            if nb is None:
                break
            cur = nb
            wx, wy = cur[0] + 0.5, cur[1] + 0.5
            if i > 0:
                ok = True
                d = math.hypot(wx - px, wy - py)
                n = int(d / 0.3) + 1
                for j in range(1, n + 1):
                    f = j / n
                    if not self.free(px + (wx - px) * f, py + (wy - py) * f, 0.33):
                        ok = False
                        break
                if not ok:
                    break
            best = (wx, wy)
        if best is None:
            return (tx, ty)
        if field[cur[0] * 16 + cur[1]] == 0 and math.hypot(tx - best[0], ty - best[1]) < 1.0:
            return (tx, ty)
        return best

    # ---------- shells ----------
    def sim_shell(self, sh, n, dt):
        x, y = sh['x'], sh['y']
        vx, vy = sh['vx'], sh['vy']
        b = sh['bounces_left']
        own = sh['own']
        bounced = False
        out = []
        dead = False
        for _ in range(n):
            if dead:
                out.append(None)
                continue
            nx = x + vx * dt
            ny = y + vy * dt
            if self.wall(int(math.floor(nx)), int(math.floor(ny))):
                if b <= 0:
                    dead = True
                    out.append(None)
                    continue
                b -= 1
                bounced = True
                wx = self.wall(int(math.floor(nx)), int(math.floor(y)))
                wy = self.wall(int(math.floor(x)), int(math.floor(ny)))
                if wx and not wy:
                    vx = -vx
                elif wy and not wx:
                    vy = -vy
                else:
                    vx = -vx
                    vy = -vy
                nx = x + vx * dt
                ny = y + vy * dt
                if self.wall(int(math.floor(nx)), int(math.floor(ny))):
                    nx, ny = x, y
            x, y = nx, ny
            if own and not bounced:
                out.append(None)
            else:
                out.append((x, y))
        return out

    # ---------- aiming ----------
    def lead(self, px, py, ex, ey, vx, vy):
        if vx * vx + vy * vy < 0.04:
            return ex, ey
        rx = ex - px
        ry = ey - py
        d = math.hypot(rx, ry)
        a = vx * vx + vy * vy - 36.0
        b = 2 * (rx * vx + ry * vy)
        c = rx * rx + ry * ry
        t = d / 6.0
        if a < -1e-6:
            disc = b * b - 4 * a * c
            if disc >= 0:
                sq = math.sqrt(disc)
                t1 = (-b - sq) / (2 * a)
                t2 = (-b + sq) / (2 * a)
                tt = max(t1, t2)
                if tt > 0:
                    t = tt
        t = min(t, 1.5)
        for _ in range(4):
            qx = ex + vx * t
            qy = ey + vy * t
            if 0.5 < qx < 15.5 and 0.5 < qy < 15.5 and not self.wall(int(qx), int(qy)):
                return qx, qy
            t *= 0.5
        return ex, ey

    # ---------- hull command for a desired direction ----------
    def cmd_for(self, ang, h):
        a = wrap(ang - h)
        if abs(a) > 1.9:
            a2 = wrap(a - PI)
            drive = -1
        else:
            a2 = a
            drive = 1
        turn = 0
        if abs(a2) > 0.08:
            turn = 1 if a2 > 0 else -1
        if abs(a2) > 1.2:
            drive = 0
        return drive, turn, a2

    # ---------- main ----------
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            return {'drive': 0, 'turn': 0, 'turret': 0, 'fire': False}

    def _act(self, obs):
        if obs.get('walls') is not None:
            self.walls = [list(r) for r in obs['walls']]
            self.free_cells = [(i, j) for i in range(16) for j in range(16) if self.walls[i][j] != 1]
        if self.walls is None:
            self.walls = [[1 if (i in (0, 15) or j in (0, 15)) else 0 for j in range(16)] for i in range(16)]
            self.free_cells = [(i, j) for i in range(1, 15) for j in range(1, 15)]
        dt = obs.get('dt', 1 / 15.0)
        t = obs['t']
        s = obs['self']
        px, py, h, tu = s['x'], s['y'], s['heading'], s['turret']
        spd = s.get('speed', 0.0)
        en = obs['enemy']
        zh = obs['zone_half']

        om = 0.0
        if self.prev_heading is not None:
            om = wrap(h - self.prev_heading)
        self.prev_heading = h

        if en is not None:
            ex, ey = en['x'], en['y']
            if self.prev_enemy is not None:
                vx = (ex - self.prev_enemy[0]) / dt
                vy = (ey - self.prev_enemy[1]) / dt
                sp = math.hypot(vx, vy)
                if sp > 2.2:
                    vx *= 2.2 / sp
                    vy *= 2.2 / sp
                self.ev = (0.2 * self.ev[0] + 0.8 * vx, 0.2 * self.ev[1] + 0.8 * vy)
            else:
                self.ev = (0.0, 0.0)
            self.prev_enemy = (ex, ey)
            self.chase = (ex, ey)
            self.chase_t = t
        else:
            self.prev_enemy = None

        # shells
        NS = 14
        trajs = []
        for sh in obs['shells']:
            tr = self.sim_shell(sh, NS, dt)
            if any(p is not None for p in tr):
                trajs.append(tr)

        # stuck detection
        self.pos_hist.append((px, py))
        if len(self.pos_hist) > 12:
            self.pos_hist.pop(0)
        if (self.escape == 0 and len(self.pos_hist) == 12 and self.last_drive != 0 and
                math.hypot(px - self.pos_hist[0][0], py - self.pos_hist[0][1]) < 0.15):
            lid = obs['lidar']
            m = max(lid)
            opts = [k for k in range(32) if lid[k] >= m - 0.5]
            k = random.choice(opts)
            self.escape_ang = h + TWO_PI * k / 32
            self.escape = 12
            self.pos_hist = []

        outzone = max(abs(px - 8), abs(py - 8)) > zh - 0.5 and zh < 7.9

        vis = en is not None
        ang_des = None
        tgt = None
        if not vis:
            if outzone or t > 540:
                tgt = (8.0, 8.0)
                if not outzone and max(abs(px - 8), abs(py - 8)) < 1.5:
                    tgt = None
            if tgt is None:
                if self.chase is not None and t - self.chase_t < 90 and \
                        math.hypot(self.chase[0] - px, self.chase[1] - py) > 0.8:
                    tgt = self.chase
                else:
                    if self.chase is not None:
                        self.chase = None
                        self.chase_t = -999
                    if (self.patrol is None or t - self.patrol_t > 200 or
                            math.hypot(self.patrol[0] - px, self.patrol[1] - py) < 1.0):
                        cells = self.free_cells
                        best = None
                        for _ in range(8):
                            c = random.choice(cells)
                            cxm, cym = c[0] + 0.5, c[1] + 0.5
                            if t > 540 and max(abs(cxm - 8), abs(cym - 8)) > max(zh - 1.0, 1.0):
                                continue
                            d = math.hypot(cxm - px, cym - py)
                            if best is None or (d > 5 and best[1] <= 5) or (d > 5 and random.random() < 0.5):
                                best = (c, d)
                        if best is None:
                            best = ((8, 8), 0)
                        self.patrol = (best[0][0] + 0.5, best[0][1] + 0.5)
                        self.patrol_t = t
                    tgt = self.patrol
            wp = self.waypoint(px, py, tgt[0], tgt[1])
            ang_des = math.atan2(wp[1] - py, wp[0] - px)

        D = 4.0
        ux = uy = 0.0
        dE = 0.0
        threat = False
        if vis:
            ex, ey = en['x'], en['y']
            dx0, dy0 = ex - px, ey - py
            dE = math.hypot(dx0, dy0) + 1e-9
            ux, uy = dx0 / dE, dy0 / dE
            # is the enemy turret lined up on me?
            try:
                eb = math.atan2(-dy0, -dx0)
                if abs(wrap(en['turret'] - eb)) < 0.3:
                    threat = True
            except Exception:
                threat = False
            pf = 0.18 if threat else 0.06
            if random.random() < pf:
                self.strafe = -self.strafe

        cand_list = [(self.cands[k], self.cc[k], self.cs[k], k) for k in range(16)]
        hb = [h, h + PI, h + PI / 2, h - PI / 2]
        for j in range(4):
            cand_list.append((hb[j], math.cos(hb[j]), math.sin(hb[j]), 18 + j))
        if ang_des is not None:
            cand_list.append((ang_des, math.cos(ang_des), math.sin(ang_des), 16))
        if vis:
            cand_list.append((None, 0.0, 0.0, 17))

        have_shells = len(trajs) > 0
        best_sc = -1e18
        best_ang = None
        best_idx = -1
        for ang, dx, dy, idx in cand_list:
            pen = 0.0
            tn = 0.0
            dr = 0
            if ang is not None:
                for dist, w in ((0.45, 50), (0.9, 12), (1.4, 4)):
                    if not self.free(px + dx * dist, py + dy * dist, 0.33):
                        pen += w
                dr, _tt, a2 = self.cmd_for(ang, h)
                tn = abs(a2)

            if have_shells:
                x, y, hh, sp = px, py, h, spd
                hit = [False] * len(trajs)
                for k in range(NS):
                    if ang is None:
                        drive = 0
                    else:
                        drive, trn, a2 = self.cmd_for(ang, hh)
                        if trn:
                            stp = min(abs(a2), 2.5 * dt)
                            hh += stp if a2 > 0 else -stp
                    tv = 2.0 * drive if drive > 0 else 1.0 * drive
                    if sp < tv:
                        sp = min(tv, sp + 4.0 * dt)
                    else:
                        sp = max(tv, sp - 4.0 * dt)
                    x += math.cos(hh) * sp * dt
                    y += math.sin(hh) * sp * dt
                    for i in range(len(trajs)):
                        if hit[i]:
                            continue
                        p = trajs[i][k]
                        if p is None:
                            continue
                        if (p[0] - x) ** 2 + (p[1] - y) ** 2 < 0.30:
                            hit[i] = True
                            pen += 100 + (NS - k) * 3

            sc = -pen
            if ang is not None:
                ex1, ey1 = px + dx * 1.0, py + dy * 1.0
                o = max(abs(ex1 - 8), abs(ey1 - 8)) - (zh - 0.7)
                if o > 0:
                    sc -= 4.0 * o
                sc -= 0.5 * tn
                if dr < 0:
                    sc -= 0.2
                if dr == 0:
                    sc -= 0.6
                if vis:
                    rc = dx * ux + dy * uy
                    cr = ux * dy - uy * dx
                    if dE > D + 0.7:
                        sc += 1.5 * rc
                    elif dE < D - 0.7:
                        sc -= 1.5 * rc
                    sc += (2.2 if threat else 1.2) * cr * self.strafe
                    if threat:
                        sc -= 0.8 * abs(rc) * 0.5
                        if dr == 0:
                            sc -= 0.8
                    if dE < 2.0:
                        sc -= 1.0 * rc
                else:
                    sc += 2.5 * math.cos(ang - ang_des)
            elif vis and threat:
                sc -= 1.0
            if idx == self.prev_idx:
                sc += 0.3
            if sc > best_sc:
                best_sc = sc
                best_ang = ang
                best_idx = idx
        self.prev_idx = best_idx

        if vis and best_ang is not None and best_sc < -40 and random.random() < 0.3:
            self.strafe = -self.strafe

        ang = best_ang
        if self.escape > 0:
            self.escape -= 1
            ang = self.escape_ang

        drive = 0
        turn = 0
        if ang is not None:
            drive, turn, _a2 = self.cmd_for(ang, h)
        self.last_drive = drive

        # ---------- turret / firing ----------
        aim = None
        d = 0.0
        if vis:
            ex, ey = en['x'], en['y']
            qx, qy = self.lead(px, py, ex, ey, self.ev[0], self.ev[1])
            if not self.los(px, py, qx, qy):
                qx, qy = ex, ey
            aim = math.atan2(qy - py, qx - px)
            d = math.hypot(qx - px, qy - py)
        else:
            if self.chase is not None and t - self.chase_t < 45:
                aim = math.atan2(self.chase[1] - py, self.chase[0] - px)
            elif ang_des is not None:
                aim = ang_des
            else:
                aim = h

        ready = (vis and s['reload'] < 0.08 and s['shells_left'] > 0 and d < 10.0)
        raw = wrap(aim - tu)
        # freeze the hull turn right before a shot (no incoming shells)
        if ready and not have_shells and abs(raw) < 0.3 and turn != 0:
            turn = 0

        w_cur = om / dt
        w_cmd = turn * 2.5
        dw = w_cmd - w_cur
        lim = 10.0 * dt
        if dw > lim:
            dw = lim
        elif dw < -lim:
            dw = -lim
        rot = (w_cur + dw) * dt

        e = wrap(raw - rot)
        tcmd = 0
        if abs(e) > 0.1:
            tcmd = 1 if e > 0 else -1
        fire = False
        if ready and tcmd == 0:
            espd = math.hypot(self.ev[0], self.ev[1])
            rad = 0.42 if espd < 0.8 else 0.38
            tol = max(math.atan2(rad, max(d, 0.5)), 0.05)
            if abs(e) < tol and self.los(px, py, px + math.cos(aim) * d, py + math.sin(aim) * d):
                fire = True

        return {'drive': drive, 'turn': turn, 'turret': tcmd, 'fire': fire}
