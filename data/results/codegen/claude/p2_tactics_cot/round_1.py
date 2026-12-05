# PLAN (behaviours and interaction)
# 1. Memory: keep the wall grid; estimate enemy velocity from consecutive sightings;
#    remember the last seen enemy position (chase target) for ~6 s.
# 2. Aim: solve the intercept quadratic (shell 6 m/s) for the lead point, and compensate
#    the turret's world angle for hull rotation. Fire only if reloaded, the line to the
#    lead point is wall-free, and the angular error is within the target's apparent size.
# 3. Movement is a candidate-direction planner (16 directions + stay). Each candidate is scored on:
#    - wall clearance
#    - predicted shell danger: every shell, own after its first bounce included, is simulated
#      with a bounce for ~0.9 s against my predicted motion, including turn delay and acceleration
#    - safe-zone penalty
#    - combat terms when the enemy is visible: keep ~4 m range, strafe with random side flips
#    - navigation terms when it is not: follow the BFS path to the target
# 4. Targets when the enemy is hidden: the safe-zone centre when outside the zone or late in
#    the match, then the last seen position, then random patrol cells.
# 5. The turret tracks the last known enemy position or the travel direction while searching.
# 6. A stuck detector triggers a short escape along the longest lidar beam.
# 7. The hull command comes from the chosen heading: reverse if the target is behind,
#    turn first if the error is large.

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
        if dcur < 0:
            return (tx, ty)
        if dcur == 0:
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
        t = min(t, 1.8)
        for _ in range(4):
            qx = ex + vx * t
            qy = ey + vy * t
            if 0.5 < qx < 15.5 and 0.5 < qy < 15.5 and not self.wall(int(qx), int(qy)):
                return qx, qy
            t *= 0.5
        return ex, ey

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
                self.ev = (0.5 * self.ev[0] + 0.5 * vx, 0.5 * self.ev[1] + 0.5 * vy)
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

        # decide candidate scoring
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
                    if self.chase is not None and t - self.chase_t >= 90:
                        self.chase = None
                    elif self.chase is not None:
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
                            best = (((8, 8)), 0)
                        self.patrol = (best[0][0] + 0.5, best[0][1] + 0.5)
                        self.patrol_t = t
                    tgt = self.patrol
            wp = self.waypoint(px, py, tgt[0], tgt[1])
            ang_des = math.atan2(wp[1] - py, wp[0] - px)

        if vis:
            ex, ey = en['x'], en['y']
            dx0, dy0 = ex - px, ey - py
            dE = math.hypot(dx0, dy0) + 1e-9
            ux, uy = dx0 / dE, dy0 / dE
            D = 4.0
            if random.random() < 0.04:
                self.strafe = -self.strafe

        cand_list = [(self.cands[k], self.cc[k], self.cs[k], k) for k in range(16)]
        if ang_des is not None:
            cand_list.append((ang_des, math.cos(ang_des), math.sin(ang_des), 16))
        if vis:
            cand_list.append((None, 0.0, 0.0, 17))

        best_sc = -1e18
        best_ang = None
        best_idx = -1
        for ang, dx, dy, idx in cand_list:
            pen = 0.0
            if ang is not None:
                for dist, w in ((0.45, 50), (0.9, 12), (1.4, 4)):
                    if not self.free(px + dx * dist, py + dy * dist, 0.33):
                        pen += w
                a = wrap(ang - h)
                fwd = abs(a) < 1.9
                aa = abs(a) if fwd else PI - abs(a)
                delay = aa / 2.5
                spf = 1.0 if fwd else 0.5
            for tr_i in trajs:
                for k in range(NS):
                    p = tr_i[k]
                    if p is None:
                        continue
                    if ang is None:
                        mx, my = px, py
                    else:
                        et = (k + 1) * dt - delay - 0.1
                        if et < 0:
                            et = 0.0
                        dd = min(2 * et * et, 2 * et - 0.5) * spf
                        sgn = 1.0 if fwd else -1.0
                        mx = px + math.cos(h + (0 if fwd else 0)) * 0  # placeholder no-op
                        mx = px + dx * dd
                        my = py + dy * dd
                    if (p[0] - mx) ** 2 + (p[1] - my) ** 2 < 0.42:
                        pen += 100 + (NS - k) * 3
                        break
            sc = -pen
            if ang is not None:
                ex1, ey1 = px + dx * 1.0, py + dy * 1.0
                o = max(abs(ex1 - 8), abs(ey1 - 8)) - (zh - 0.7)
                if o > 0:
                    sc -= 4.0 * o
                sc += 0.3 * abs(math.cos(ang - h))
                if vis:
                    rc = dx * ux + dy * uy
                    cr = ux * dy - uy * dx
                    if dE > D + 0.7:
                        sc += 1.5 * rc
                    elif dE < D - 0.7:
                        sc -= 1.5 * rc
                    sc += 1.2 * cr * self.strafe
                    if dE < 2.0:
                        sc -= 1.0 * rc
                else:
                    sc += 2.5 * math.cos(ang - ang_des)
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
            a = wrap(ang - h)
            if abs(a) > 1.9:
                a2 = wrap(a - PI)
                drive = -1
            else:
                a2 = a
                drive = 1
            if abs(a2) > 0.08:
                turn = 1 if a2 > 0 else -1
            if abs(a2) > 1.2:
                drive = 0
        self.last_drive = drive

        # turret
        fire = False
        aim = None
        if vis:
            ex, ey = en['x'], en['y']
            qx, qy = self.lead(px, py, ex, ey, self.ev[0], self.ev[1])
            if not self.los(px, py, qx, qy):
                qx, qy = ex, ey
            aim = math.atan2(qy - py, qx - px)
            d = math.hypot(qx - px, qy - py)
            err = wrap(aim - tu)
            errp = wrap(err - om)
            tol = math.atan2(0.33, max(d, 0.5)) * 0.9
            if (abs(errp) < tol and s['reload'] < 0.07 and s['shells_left'] > 0
                    and d < 10.0 and self.los(px, py, qx, qy)):
                fire = True
        else:
            if self.chase is not None and t - self.chase_t < 45:
                aim = math.atan2(self.chase[1] - py, self.chase[0] - px)
            elif ang_des is not None:
                aim = ang_des
            else:
                aim = h
        err = wrap(aim - tu)
        errp = wrap(err - om)
        tcmd = 0
        if abs(errp) >= 0.1:
            tcmd = 1 if errp > 0 else -1

        return {'drive': drive, 'turn': turn, 'turret': tcmd, 'fire': fire}
