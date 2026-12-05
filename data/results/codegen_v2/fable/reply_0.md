```python
# TankLeague controller -- design summary
# 1. Survival: every shell, fragment, frag burst and missile near me is traced
#    forward 1.5 s with the wall-bounce rules. Goto-point plans (navigation,
#    the committed dodge, 20 escape points, stay) are run through a 30 Hz
#    model of my tank; a plan that gets hit is never picked while a clean
#    one exists. Mines and enemy laser beams act as penalty zones.
# 2. Self-calibration: the engine's bounce handling and the instant a shot
#    leaves the barrel are inferred online by comparing predictions with
#    observed shells.
# 3. Shooting: each step a set of turret angles (direct lead, remembered
#    hits, rotating scan) is traced with ricochets against predicted enemy
#    positions; the turret (plus hull when holding) slews to the best one.
#    I fire when the traced shot hits, choosing the fan size (1/2/3) by
#    target HP, shield and flight time; shots that return to me are refused.
# 4. Movement: BFS over cells (mines blocked), string-pulled path following,
#    races for power-ups, approach/hold/cover stances, missile flight.
# 5. Weapons: laser by exact mirror trace, homing only when an enemy is
#    nearer to the missile than I am, frag by burst point, mine while driving.

import math
import random

PI = math.pi
TAU = 2.0 * math.pi
HALF = 0.5 * math.pi
DT = 1.0 / 30.0
DV = 20.0 / 30.0
DW = 40.0 / 30.0
TUR = 4.0 / 30.0
KH = 45
KM = 14
HIT2 = 0.2116
FAN = 6.0 * math.pi / 180.0
VAL = {"shield": 9.0, "laser": 10.0, "triple": 9.0, "rapid": 7.5,
       "homing": 6.0, "frag": 5.0, "mine": 4.5}
WEAPONS = ("laser", "homing", "frag", "mine")


def _wrap(a):
    return (a + PI) % TAU - PI


def _hull(w, ct):
    tw = 3.6 * ct
    d = tw - w
    if d > DW:
        w += DW
    elif d < -DW:
        w -= DW
    else:
        w = tw
    a = w * DT
    d = tw - w
    if d > DW:
        w += DW
    elif d < -DW:
        w -= DW
    else:
        w = tw
    return a, w * DT, w


def _zero():
    return {"drive": 0, "turn": 0, "turret": 0, "fire": 0}


class Controller:
    ready = False
    booted = False

    def act(self, obs):
        try:
            if not self.booted:
                self._boot()
            return self._act(obs)
        except Exception:
            self.pred_h = None
            self.commit = None
            return _zero()

    def _boot(self):
        self.booted = True
        self.n = 0
        self.w = 0.0
        self.prev_h = None
        self.pred_h = None
        self.alive_prev = False
        self.bmode = 0
        self.bvotes = [0, 0, 0, 0]
        self.bcal_n = 0
        self.fmode = 1
        self.fvotes = [0, 0, 0]
        self.fire_cal = None
        self.prev_sh = None
        self.commit = None
        self.target_id = -1
        self.aim_mem = []
        self.scan_ptr = 0
        self.scan_off = 0.0
        self.bfs_cell = -1
        self.bfs_sig = None
        self.bfs_n = -100
        self.dist = None
        self.par = None
        self.order = None
        self.mine_seen = {}
        self.flee_pt = None
        self.flee_n = -100
        self.cover_c = None
        self.cover_n = -100
        self.wp_prev = None
        self.wp_since = 0
        self.stuck_x = 0.0
        self.stuck_y = 0.0
        self.unstick_until = -1
        self.unstick_pt = (0.0, 0.0)
        self.rng = random.Random(7)
        self.occ = None
        self.cm = None
        self.laser_danger = False
        self.holding = False

    # ------------------------------------------------------------ setup
    def _setup(self, walls):
        NX = len(walls)
        NY = len(walls[0])
        NN = NX * NY
        self.NX = NX
        self.NY = NY
        self.NN = NN
        W = [1] * NN
        for ix in range(1, NX - 1):
            col = walls[ix]
            b = ix * NY
            for iy in range(1, NY - 1):
                if not col[iy]:
                    W[b + iy] = 0
        near = [1] * NN
        NB = [()] * NN
        for ix in range(1, NX - 1):
            for iy in range(1, NY - 1):
                c = ix * NY + iy
                if W[c]:
                    continue
                if not (W[c - 1] or W[c + 1] or W[c - NY] or W[c + NY] or
                        W[c - NY - 1] or W[c - NY + 1] or W[c + NY - 1] or W[c + NY + 1]):
                    near[c] = 0
                NB[c] = tuple([q for q in (c + 1, c - 1, c + NY, c - NY) if not W[q]])
        self.W = W
        self.near = near
        self.NB = NB
        self.reach2 = [(0.85 + 0.0867 * k) ** 2 for k in range(KH + 3)]
        self.lim2 = [(1.0 + 0.0867 * KH + 0.2 * (KH - k)) ** 2 for k in range(KH + 3)]

    # ------------------------------------------------------------ main
    def _act(self, obs):
        me = obs["self"]
        if not self.ready:
            walls = obs.get("walls")
            if walls is None:
                return _zero()
            self._setup(walls)
            self.ready = True
        self.n += 1
        n = self.n
        shells = obs.get("shells") or ()
        if not me.get("alive", True):
            self.alive_prev = False
            self.commit = None
            self.fire_cal = None
            self.prev_sh = None
            self.aim_mem = []
            self.wp_prev = None
            self.holding = False
            return _zero()
        myid = me.get("id", -1)
        x = me["x"]
        y = me["y"]
        h = me["heading"]
        T = me["turret"]
        v = me.get("speed", 0.0) or 0.0
        NY = self.NY
        W = self.W
        c0 = int(x) * NY + int(y)
        if W[c0]:
            for q in (c0 + 1, c0 - 1, c0 + NY, c0 - NY):
                if 0 <= q < self.NN and not W[q]:
                    c0 = q
                    break
        # turn-rate model
        if (not self.alive_prev) or self.prev_h is None:
            self.w = 0.0
        elif self.pred_h is None or abs(_wrap(h - self.pred_h)) > 0.02:
            ww = _wrap(h - self.prev_h) / (2.0 * DT)
            self.w = 3.6 if ww > 3.6 else (-3.6 if ww < -3.6 else ww)
        self.alive_prev = True
        w = self.w
        # online calibration
        try:
            if self.bcal_n < 40 and n < 1200:
                if self.prev_sh:
                    self._cal_bounce(shells)
                self.prev_sh = [(s["x"], s["y"], s["vx"] * DT, s["vy"] * DT,
                                 s.get("owner"), s.get("bounces_left", 0)) for s in shells]
            if self.fire_cal is not None:
                self._cal_fire(shells, myid)
        except Exception:
            self.prev_sh = None
        shield = me.get("shield", 0) or 0
        wp = me.get("weapon")
        if wp != self.wp_prev:
            self.wp_prev = wp
            self.wp_since = n
        lasermode = wp == "laser"
        # enemies
        cos = math.cos
        sin = math.sin
        sqrt = math.sqrt
        E = []
        for tk in obs.get("tanks") or ():
            if not tk.get("alive", True):
                continue
            ex = tk["x"]
            ey = tk["y"]
            dx = ex - x
            dy = ey - y
            d = sqrt(dx * dx + dy * dy)
            ux = 0.0
            uy = 0.0
            kc = 0
            sp = tk.get("speed", 0.0) or 0.0
            if (not lasermode) and (sp > 0.4 or sp < -0.4):
                eh = tk.get("heading", 0.0) or 0.0
                ux = sp * cos(eh) * DT
                uy = sp * sin(eh) * DT
                for f in (6, 12, 18):
                    if W[int(ex + ux * (f + 4)) * NY + int(ey + uy * (f + 4))]:
                        break
                    kc = f
            los = self._los(x, y, ex, ey) if d < 24.0 else False
            E.append([ex, ey, ux, uy, kc, 0, d, los, tk.get("hp", 2),
                      tk.get("shield", 0) or 0, tk.get("id", -1), tk, 0.0])
        E.sort(key=lambda e: e[6])
        occ = W[:]
        self.occ = occ
        self.cm = {}
        mark = self._mark
        for i in range(len(E)):
            e = E[i]
            e[5] = i
            kc = e[4]
            mark(e, e[0], e[1], e[0] + e[2] * kc, e[1] + e[3] * kc, 0.9)
        mark((x, y, 0.0, 0.0, 0, -1), x, y, x, y, 0.75)
        # threats and hazards
        self.laser_danger = False
        thr, Kmax = self._threats(obs, shells, x, y, myid)
        hz, blocked = self._hazards(obs, E, x, y, shield)
        # path distances from my cell
        sig = tuple(blocked)
        if c0 != self.bfs_cell or sig != self.bfs_sig or n - self.bfs_n > 20:
            self.dist, self.par, self.order = self._bfs(c0, blocked)
            self.bfs_cell = c0
            self.bfs_sig = sig
            self.bfs_n = n
        dist = self.dist
        # target choice
        tgt = None
        bs = -1e18
        scores = obs.get("scores") or ()
        maxp = max(scores) if scores else 0
        for e in E:
            c = int(e[0]) * NY + int(e[1])
            pd = dist[c]
            if pd < 0 or pd >= 9000:
                pd = e[6] * 1.5 + 12.0
            e[12] = pd
            s = -float(pd)
            if not e[7]:
                s -= 2.0
            if e[8] <= 1:
                s += 6.0
            if e[9] > 0:
                s -= 6.0
            if e[10] == self.target_id:
                s += 3.0
            if maxp > 0 and (e[11].get("points", 0) or 0) >= maxp:
                s += 1.5
            if s > bs:
                bs = s
                tgt = e
        self.target_id = tgt[10] if tgt is not None else -1
        pri = []
        for e in E:
            p = 0.0
            if e[8] <= 1:
                p += 20.0
            if e[9] > 0:
                p -= 15.0
            if e[10] == self.target_id:
                p += 5.0
            if maxp > 0 and (e[11].get("points", 0) or 0) >= maxp:
                p += 3.0
            pri.append(p)
        # navigation goal
        try:
            mode, px, py, holdb, hint = self._nav(obs, me, x, y, h, c0, E, tgt, myid, shield, wp)
        except Exception:
            mode = 0
            px = x
            py = y
            holdb = None
            hint = None
        if hint is None and E:
            hint = math.atan2(E[0][1] - y, E[0][0] - x)
        if n % 20 == 0:
            if (mode != 0 and Kmax == 0 and
                    (x - self.stuck_x) ** 2 + (y - self.stuck_y) ** 2 < 0.02 and
                    (px - x) ** 2 + (py - y) ** 2 > 0.3):
                a = self.rng.random() * TAU
                self.unstick_pt = (x + 1.2 * cos(a), y + 1.2 * sin(a))
                self.unstick_until = n + 10
            self.stuck_x = x
            self.stuck_y = y
        if n < self.unstick_until:
            px, py = self.unstick_pt
            mode = self._mode_for(x, y, h, px, py)
            holdb = None
        drive, turn, dodging = self._move(x, y, h, v, w, mode, px, py, thr, Kmax, hz)
        hull_free = False
        eh = None
        if (not dodging) and mode == 0 and holdb is not None:
            eh = _wrap(holdb + HALF - h)
            if eh > HALF:
                eh -= PI
            elif eh < -HALF:
                eh += PI
            drive = 0
            if abs(eh) > 0.4:
                e2 = eh - w * abs(w) * 0.0125
                turn = 1 if e2 > 0.1 else (-1 if e2 < -0.1 else 0)
            else:
                turn = 0
                hull_free = True
        fire = 0
        cr = 0
        try:
            fire, cr, turn = self._aimfire(me, x, y, h, T, w, v, drive, turn,
                                           hull_free, eh, E, pri, hint)
        except Exception:
            fire = 0
            cr = 0
        a1, a2, w2 = _hull(w, turn)
        self.w = w2
        self.pred_h = h + a1 + a2
        self.prev_h = h
        return {"drive": int(drive), "turn": int(turn), "turret": int(cr), "fire": int(fire)}

    # ------------------------------------------------------ calibration
    def _cal_bounce(self, shells):
        prev = self.prev_sh
        W = self.W
        NY = self.NY
        cnt = 0
        for (sx, sy, vx, vy, own, bl) in prev:
            if bl <= 0:
                continue
            if not (W[int(sx + vx) * NY + int(sy + vy)] or
                    W[int(sx + 2 * vx) * NY + int(sy + 2 * vy)]):
                continue
            cnt += 1
            if cnt > 4:
                break
            cands = []
            for q in shells:
                if q.get("owner") == own and q.get("bounces_left") == bl - 1:
                    if abs(q["x"] - sx) < 0.7 and abs(q["y"] - sy) < 0.7:
                        cands.append(q)
            if not cands:
                continue
            self.bcal_n += 1
            for m in range(4):
                px = sx
                py = sy
                pvx = vx
                pvy = vy
                nb = 0
                for _ in range(2):
                    nx = px + pvx
                    ny = py + pvy
                    if W[int(nx) * NY + int(ny)]:
                        nb += 1
                        px, py, pvx, pvy = self._bounce(px, py, nx, ny, pvx, pvy, m)
                    else:
                        px = nx
                        py = ny
                if nb != 1:
                    continue
                for q in cands:
                    if (abs(q["x"] - px) < 2e-3 and abs(q["y"] - py) < 2e-3 and
                            abs(q["vx"] * DT - pvx) < 2e-3 and abs(q["vy"] * DT - pvy) < 2e-3):
                        self.bvotes[m] += 1
                        break
        bv = self.bvotes
        mx = max(bv)
        if mx > 0:
            self.bmode = bv.index(mx)

    def _cal_fire(self, shells, myid):
        fc = self.fire_cal
        self.fire_cal = None
        t0, a0, a1, a2, fx, fy, cntx = fc
        if self.n != t0 + 1:
            return
        sx = 0.0
        sy = 0.0
        cnt = 0
        for s in shells:
            if s.get("owner") == myid and s.get("bounces_left", 0) >= 5:
                dx = s["x"] - fx
                dy = s["y"] - fy
                if dx * dx + dy * dy < 1.21:
                    sp = math.sqrt(s["vx"] ** 2 + s["vy"] ** 2)
                    if sp > 1e-6:
                        sx += s["vx"] / sp
                        sy += s["vy"] / sp
                        cnt += 1
        if cnt != cntx or cnt == 0:
            return
        am = math.atan2(sy, sx)
        e = [abs(_wrap(am - a0)), abs(_wrap(am - a1)), abs(_wrap(am - a2))]
        spread = max(abs(_wrap(a1 - a0)), abs(_wrap(a2 - a1)))
        if spread < 0.03:
            return
        m = e.index(min(e))
        if e[m] < 0.02:
            self.fvotes[m] += 1
            self.fmode = self.fvotes.index(max(self.fvotes))

    # --------------------------------------------------------- geometry
    def _los(self, x0, y0, x1, y1):
        W = self.W
        NY = self.NY
        dx = x1 - x0
        dy = y1 - y0
        ax = dx if dx >= 0 else -dx
        ay = dy if dy >= 0 else -dy
        m = ax if ax > ay else ay
        k = int(m * 4.0) + 1
        sx = dx / k
        sy = dy / k
        for _ in range(k):
            x0 += sx
            y0 += sy
            if W[int(x0) * NY + int(y0)]:
                return False
        return True

    def _fat(self, x0, y0, x1, y1):
        dx = x1 - x0
        dy = y1 - y0
        d = math.sqrt(dx * dx + dy * dy)
        if d < 1e-6:
            return True
        ox = -dy / d * 0.33
        oy = dx / d * 0.33
        los = self._los
        return (los(x0, y0, x1, y1) and los(x0 + ox, y0 + oy, x1 + ox, y1 + oy) and
                los(x0 - ox, y0 - oy, x1 - ox, y1 - oy))

    def _bfs(self, start, blocked):
        NN = self.NN
        NB = self.NB
        dist = [-1] * NN
        par = [-1] * NN
        for b in blocked:
            dist[b] = 9999
        dist[start] = 0
        q = [start]
        qi = 0
        while qi < len(q):
            c = q[qi]
            qi += 1
            d = dist[c] + 1
            for nb in NB[c]:
                if dist[nb] < 0:
                    dist[nb] = d
                    par[nb] = c
                    q.append(nb)
        return dist, par, q

    def _path_to(self, ct):
        dist = self.dist
        d = dist[ct]
        if d < 0 or d >= 9000:
            return None
        par = self.par
        path = [ct]
        c = ct
        guard = 0
        while par[c] >= 0 and guard < 2000:
            c = par[c]
            path.append(c)
            guard += 1
        path.reverse()
        return path

    def _look(self, path, x, y, gx, gy):
        NY = self.NY
        m = len(path)
        if m <= 1:
            if gx is not None:
                return gx, gy
            c = path[0]
            return (c // NY) + 0.5, (c % NY) + 0.5
        best = 1
        lim = m - 1 if m - 1 < 7 else 7
        fat = self._fat
        j = 2
        while j <= lim:
            c = path[j]
            if fat(x, y, (c // NY) + 0.5, (c % NY) + 0.5):
                best = j
                j += 1
            else:
                break
        if best == m - 1 and gx is not None:
            if m <= 2 or fat(x, y, gx, gy):
                return gx, gy
        c = path[best]
        return (c // NY) + 0.5, (c % NY) + 0.5

    def _mode_for(self, x, y, h, px, py):
        dx = px - x
        dy = py - y
        if dx * dx + dy * dy < 2.6:
            e = abs(_wrap(math.atan2(dy, dx) - h))
            if e > 2.2:
                return -1
        return 1

    def _mark(self, rec, x0, y0, x1, y1, m):
        occ = self.occ
        cm = self.cm
        NY = self.NY
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        ia = int(x0 - m)
        ib = int(x1 + m)
        ja = int(y0 - m)
        jb = int(y1 + m)
        if ia < 0:
            ia = 0
        if ja < 0:
            ja = 0
        if ib > self.NX - 1:
            ib = self.NX - 1
        if jb > NY - 1:
            jb = NY - 1
        for ix in range(ia, ib + 1):
            b = ix * NY
            for iy in range(ja, jb + 1):
                c = b + iy
                o = occ[c]
                if o == 0:
                    occ[c] = 2
                    cm[c] = [rec]
                elif o == 2:
                    cm[c].append(rec)

    # ------------------------------------------------------ projectiles
    def _bounce(self, x, y, nx, ny, vx, vy, mode):
        W = self.W
        NY = self.NY
        hx = W[int(nx) * NY + int(y)]
        hy = W[int(x) * NY + int(ny)]
        if not hx and not hy:
            hx = 1
            hy = 1
        if mode == 0:
            if hx:
                vx = -vx
            if hy:
                vy = -vy
            return x, y, vx, vy
        if mode == 1:
            if hx:
                vx = -vx
            if hy:
                vy = -vy
            tx = x + vx
            ty = y + vy
            if W[int(tx) * NY + int(ty)]:
                return x, y, vx, vy
            return tx, ty, vx, vy
        if mode == 2:
            if hx:
                b = int(nx) if vx > 0 else int(nx) + 1
                nx = 2.0 * b - nx
                vx = -vx
            if hy:
                b = int(ny) if vy > 0 else int(ny) + 1
                ny = 2.0 * b - ny
                vy = -vy
            if W[int(nx) * NY + int(ny)]:
                return x, y, vx, vy
            return nx, ny, vx, vy
        ox = x
        oy = y
        if hx:
            vx = -vx
        else:
            x = nx
        if hy:
            vy = -vy
        else:
            y = ny
        if W[int(x) * NY + int(y)]:
            return ox, oy, vx, vy
        return x, y, vx, vy

    def _trace(self, x, y, vx, vy, bl, maxk, selfneed, mode):
        # returns (hit index, step, miss distance, self hit, near index, near d2, bounces)
        occ = self.occ
        cm = self.cm
        NY = self.NY
        bn = 0
        nidx = -1
        nd2 = 1e9
        sp = math.sqrt(vx * vx + vy * vy)
        for k in range(1, maxk + 1):
            nx = x + vx
            ny = y + vy
            c = int(nx) * NY + int(ny)
            o = occ[c]
            if o:
                if o == 1:
                    if bl <= 0:
                        return (-1, k, 0.0, False, nidx, nd2, bn)
                    bl -= 1
                    bn += 1
                    x, y, vx, vy = self._bounce(x, y, nx, ny, vx, vy, mode)
                    continue
                x = nx
                y = ny
                for tk in cm[c]:
                    f = tk[4]
                    if k < f:
                        f = k
                    dx = tk[0] + tk[2] * f - x
                    dy = tk[1] + tk[3] * f - y
                    d2 = dx * dx + dy * dy
                    if d2 < 1.0:
                        i = tk[5]
                        if i < 0:
                            if bn >= selfneed and d2 < 0.3:
                                return (-1, k, 0.0, True, nidx, nd2, bn)
                        elif d2 < 0.16:
                            p = abs(dx * vy - dy * vx) / sp
                            if p < 0.33:
                                return (i, k, p, False, nidx, nd2, bn)
                            if d2 < nd2:
                                nd2 = d2
                                nidx = i
                        elif d2 < nd2:
                            nd2 = d2
                            nidx = i
            else:
                x = nx
                y = ny
        return (-1, maxk, 0.0, False, nidx, nd2, bn)

    def _tshell(self, sx, sy, vx, vy, bl, live, mx, my, thr, K):
        W = self.W
        NY = self.NY
        reach2 = self.reach2
        lim2 = self.lim2
        mode = self.bmode
        for k in range(1, K + 1):
            nx = sx + vx
            ny = sy + vy
            if W[int(nx) * NY + int(ny)]:
                if bl <= 0:
                    return
                bl -= 1
                sx, sy, vx, vy = self._bounce(sx, sy, nx, ny, vx, vy, mode)
                live = True
            else:
                sx = nx
                sy = ny
            dx = sx - mx
            dy = sy - my
            d2 = dx * dx + dy * dy
            if d2 < reach2[k]:
                if live:
                    p = (sx, sy)
                    thr[k].append(p)
                    thr[k - 1].append(p)
            elif d2 > lim2[k]:
                return

    def _tray(self, sx, sy, vx, vy, nsteps, k0, mx, my, thr):
        W = self.W
        NY = self.NY
        reach2 = self.reach2
        for j in range(1, nsteps + 1):
            k = k0 + j
            if k > KH:
                break
            sx += vx
            sy += vy
            if W[int(sx) * NY + int(sy)]:
                break
            dx = sx - mx
            dy = sy - my
            if dx * dx + dy * dy < reach2[k]:
                p = (sx, sy)
                thr[k].append(p)
                thr[k - 1].append(p)

    def _beam(self, ex, ey, a, mx, my, hz, wt):
        W = self.W
        NY = self.NY
        ca = math.cos(a)
        sa = math.sin(a)
        x = ex + 0.4 * ca
        y = ey + 0.4 * sa
        if W[int(x) * NY + int(y)]:
            return
        vx = ca * 0.25
        vy = sa * 0.25
        bl = 6
        j = 0
        for _ in range(240):
            nx = x + vx
            ny = y + vy
            if W[int(nx) * NY + int(ny)]:
                if bl <= 0:
                    return
                bl -= 1
                x, y, vx, vy = self._bounce(x, y, nx, ny, vx, vy, 2)
                continue
            x = nx
            y = ny
            dx = x - mx
            dy = y - my
            d2 = dx * dx + dy * dy
            if d2 < 6.0:
                j += 1
                if j & 1:
                    hz.append((x, y, 0.42, 0, wt))
                if d2 < 0.5:
                    self.laser_danger = True

    def _path_end(self, x, y, vx, vy, k, mode):
        W = self.W
        NY = self.NY
        for _ in range(k):
            nx = x + vx
            ny = y + vy
            if W[int(nx) * NY + int(ny)]:
                x, y, vx, vy = self._bounce(x, y, nx, ny, vx, vy, mode)
            else:
                x = nx
                y = ny
        return x, y

    def _threats(self, obs, shells, x, y, myid):
        thr = [[] for _ in range(KH + 3)]
        lim0 = self.lim2[0]
        ts = self._tshell
        tray = self._tray
        W = self.W
        NY = self.NY
        reach2 = self.reach2
        bm = self.bmode
        for s in shells:
            sx = s["x"]
            sy = s["y"]
            dx = sx - x
            dy = sy - y
            if dx * dx + dy * dy > lim0:
                continue
            bl = s.get("bounces_left", 5)
            live = True
            if s.get("owner") == myid and bl >= 5:
                live = False
            try:
                ts(sx, sy, s["vx"] * DT, s["vy"] * DT, bl, live, x, y, thr, KH)
            except Exception:
                pass
        for f in obs.get("fragments") or ():
            fx = f["x"]
            fy = f["y"]
            dx = fx - x
            dy = fy - y
            if dx * dx + dy * dy > 30.0:
                continue
            try:
                k = int((f.get("life_left", 0.6) or 0.0) / DT) + 1
                tray(fx, fy, f["vx"] * DT, f["vy"] * DT, k, 0, x, y, thr)
            except Exception:
                pass
        for f in obs.get("frags") or ():
            fx = f["x"]
            fy = f["y"]
            dx = fx - x
            dy = fy - y
            if dx * dx + dy * dy > 110.0:
                continue
            try:
                vx = f["vx"] * DT
                vy = f["vy"] * DT
                nst = int((f.get("fuse_left", 1.1) or 0.0) / DT) + 1
                own = f.get("owner") == myid
                px = fx
                py = fy
                lim = nst if nst < KH else KH
                for k in range(1, lim + 1):
                    nx = px + vx
                    ny = py + vy
                    if W[int(nx) * NY + int(ny)]:
                        px, py, vx, vy = self._bounce(px, py, nx, ny, vx, vy, bm)
                        own = False
                    else:
                        px = nx
                        py = ny
                    if not own:
                        ddx = px - x
                        ddy = py - y
                        if ddx * ddx + ddy * ddy < reach2[k]:
                            p = (px, py)
                            thr[k].append(p)
                            thr[k - 1].append(p)
                if nst <= KH - 3:
                    ddx = px - x
                    ddy = py - y
                    if ddx * ddx + ddy * ddy < 36.0:
                        for j in range(24):
                            a = j * (TAU / 24.0)
                            tray(px, py, 0.2 * math.cos(a), 0.2 * math.sin(a), 19, nst, x, y, thr)
            except Exception:
                pass
        for m in obs.get("missiles") or ():
            tg = m.get("target", -1)
            if m.get("owner") == myid and tg != myid:
                continue
            mx = m["x"]
            my = m["y"]
            dx = mx - x
            dy = my - y
            if dx * dx + dy * dy > 64.0:
                continue
            try:
                ts(mx, my, m["vx"] * DT, m["vy"] * DT, 50, True, x, y, thr, 16)
            except Exception:
                pass
        Kmax = 0
        for k in range(KH, 0, -1):
            if thr[k]:
                Kmax = k
                break
        return thr, Kmax

    def _hazards(self, obs, E, x, y, shield):
        hz = []
        blocked = []
        W = self.W
        NY = self.NY
        NX = self.NX
        n = self.n
        for mn in obs.get("mines") or ():
            mx = mn["