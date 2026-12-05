```python
# DESIGN
# - Setup: flatten walls, build 4-neighbour graph; BFS from my cell each time I change cell
#   (mine cells blocked) gives path distances to items / enemies; smoothed look-ahead steering.
# - Survival: every shell / frag / fragment / missile near me is rolled forward 1.5 s with the
#   grid-bounce rules (bounce variant self-calibrated from observed shells) into per-step threat
#   point lists.  Candidate moves (drive x turn, constant and two-phase) are simulated with tank
#   kinematics + wall sliding; the nav-preferred safe candidate is taken, else the latest hit.
#   Mines and enemy laser beams are static hazards in the same simulation.
# - Killing: enemy velocities from position deltas; every step I trace lead angles, a rotating
#   angle scan and the remembered best angle (bank shots included) through an occupancy grid of
#   predicted enemy tracks.  Turret tracks the best angle; I fire 1/2/3-shell fans chosen by
#   expected damage per reload, vetoing shots that bounce back into me.  Firing-angle timing is
#   self-calibrated.
# - Power-ups: value/distance item racing; laser fired on traced beam hit, homing/frag only when
#   an enemy is the nearer victim, mines dropped behind while moving.
# - Targeting: nearest by path with bonuses for weak, leader, sticky; hold range and strafe.
import math
import random

PI = math.pi
TAU = 2.0 * PI
DT = 1.0 / 30.0
R = 0.35
R2 = R * R
KH = 22
FAN = 6.0 * PI / 180.0
IVAL = {"shield": 11.0, "laser": 10.0, "triple": 10.0, "homing": 8.0, "rapid": 8.0,
        "frag": 5.0, "mine": 3.0}
CANDS = [(1, 0), (1, 1), (1, -1), (0, 0), (0, 1), (0, -1), (-1, 0), (-1, 1), (-1, -1)]


def _wrap(a):
    return (a + PI) % TAU - PI


class Controller:
    def __init__(self):
        self.ready = False
        self.n = 0
        self.rng = random.Random(4242)
        self.w = 0.0
        self.bmode = 0
        self.bvotes = [0, 0, 0, 0]
        self.fmode = 1
        self.fvotes = [0, 0]
        self.fire_cal = None
        self.prev_sh = []
        self.prev_pos = {}
        self.target_id = -1
        self.best = None
        self.plan = None
        self.strafe = 1
        self.strafe_until = 0
        self.bfs_cell = -1
        self.bfs_sig = None
        self.bfs_n = -99
        self.dist = None
        self.par = None
        self.stuck_x = 0.0
        self.stuck_y = 0.0
        self.unstick_until = 0
        self.unstick_pt = (0.0, 0.0)
        self.last_wp = None
        self.wp_since = 0
        self.wander = None
        self.scan_i = 0
        self.occ = None
        self.cm = None

    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            return {"drive": 0, "turn": 0, "turret": 0, "fire": 0}

    # ------------------------------------------------------------ setup
    def _setup(self, walls):
        NX = len(walls)
        NY = len(walls[0])
        W = [0] * (NX * NY)
        for ix in range(NX):
            col = walls[ix]
            b = ix * NY
            for iy in range(NY):
                if col[iy] or ix == 0 or iy == 0 or ix == NX - 1 or iy == NY - 1:
                    W[b + iy] = 1
        NB = [()] * (NX * NY)
        free = []
        for ix in range(1, NX - 1):
            for iy in range(1, NY - 1):
                c = ix * NY + iy
                if W[c]:
                    continue
                free.append(c)
                NB[c] = tuple([nb for nb in (c - NY, c + NY, c - 1, c + 1) if not W[nb]])
        self.NX = NX
        self.NY = NY
        self.NN = NX * NY
        self.W = W
        self.NB = NB
        self.free = free
        self.reach2 = [(2.6 * k / 15.0 + 0.95) ** 2 for k in range(KH + 3)]
        base = 2.6 * KH / 15.0 + 1.45
        self.lim2 = [(base + 6.0 * (KH - k) / 15.0) ** 2 if k <= KH else base * base
                     for k in range(KH + 3)]
        self.ready = True

    # ------------------------------------------------------------- main
    def _act(self, obs):
        self.n += 1
        n = self.n
        Z = {"drive": 0, "turn": 0, "turret": 0, "fire": 0}
        if not self.ready:
            wl = obs.get("walls")
            if not wl:
                return Z
            self._setup(wl)
        me = obs["self"]
        myid = me.get("id", 0)
        shells = obs.get("shells") or ()
        W = self.W
        NY = self.NY
        if sum(self.bvotes) < 8 and n < 2000:
            try:
                if self.prev_sh:
                    self._cal_bounce(shells)
                self._store_sh(shells)
            except Exception:
                self.prev_sh = []
        if (not me.get("alive", True)) or (me.get("hp", 1) or 0) <= 0:
            self.w = 0.0
            self.plan = None
            self.best = None
            self.fire_cal = None
            self.prev_pos = {}
            self.wp_since = n
            return Z
        x = me["x"]
        y = me["y"]
        h = me["heading"]
        T = me["turret"]
        v = me.get("speed", 0.0) or 0.0
        w = self.w
        wp = me.get("weapon")
        if wp != self.last_wp:
            self.last_wp = wp
            self.wp_since = n
        if self.fire_cal is not None:
            try:
                self._cal_fire(shells, myid)
            except Exception:
                self.fire_cal = None
        c0 = int(x) * NY + int(y)
        cos = math.cos
        sin = math.sin
        # enemies
        E = []
        pp = self.prev_pos
        npp = {}
        tanks = obs.get("tanks") or ()
        for tk in tanks:
            if not tk.get("alive", True):
                continue
            ex = tk["x"]
            ey = tk["y"]
            tid = tk.get("id", -1)
            npp[tid] = (ex, ey)
            p = pp.get(tid)
            vx = 0.0
            vy = 0.0
            if p is not None:
                vx = (ex - p[0]) * 0.5
                vy = (ey - p[1]) * 0.5
                if vx * vx + vy * vy > 0.012:
                    vx = 0.0
                    vy = 0.0
            kc = 0
            if vx * vx + vy * vy > 1e-5:
                for j in (4, 8, 12, 16, 20):
                    if W[int(ex + vx * j) * NY + int(ey + vy * j)]:
                        break
                    kc = j
            d = math.sqrt((ex - x) ** 2 + (ey - y) ** 2)
            E.append([ex, ey, vx, vy, kc, 0, 0.115, tk.get("hp", 2) or 0,
                      tk.get("shield", 0) or 0, tid, d, 1.0, tk])
        self.prev_pos = npp
        E.sort(key=lambda e: e[10])
        self.occ = W[:]
        self.cm = {}
        mark = self._mark
        for i in range(len(E)):
            e = E[i]
            e[5] = i
            kc = e[4]
            mark(e, e[0], e[1], e[0] + e[2] * kc, e[1] + e[3] * kc, 0.4)
        mark([x, y, 0.0, 0.0, 0, -1, 0.22], x, y, x, y, 0.5)
        # threats and hazards
        thr, Kmax = self._threats(obs, shells, x, y, myid)
        try:
            hz, blocked = self._hazards(obs, tanks, x, y)
        except Exception:
            hz = []
            blocked = []
        # path distances
        sig = tuple(blocked)
        if c0 != self.bfs_cell or sig != self.bfs_sig or n - self.bfs_n > 20:
            self.dist, self.par = self._bfs(c0, blocked)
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
            pd = dist[int(e[0]) * NY + int(e[1])]
            if pd < 0 or pd >= 9000:
                pd = e[10] * 1.5 + 12.0
            s = -float(pd)
            p = 1.0
            if e[7] <= 1:
                s += 5.0
                p += 0.6
            if e[8] > 0:
                s -= 6.0
                p -= 0.6
            if e[9] == self.target_id:
                s += 3.0
            if maxp > 0 and (e[12].get("points", 0) or 0) >= maxp:
                s += 1.5
                p += 0.2
            e[11] = p
            if s > bs:
                bs = s
                tgt = e
        if tgt is not None:
            tgt[11] += 0.3
            self.target_id = tgt[9]
        else:
            self.target_id = -1
        # navigation
        try:
            mode, px, py, holdb = self._nav(obs, me, x, y, E, tgt, wp)
        except Exception:
            mode = 1
            px = x
            py = y
            holdb = None
        hint = None
        if tgt is not None:
            if holdb is not None or self._los(x, y, tgt[0], tgt[1]):
                hint = math.atan2(tgt[1] - y, tgt[0] - x)
            elif (px - x) ** 2 + (py - y) ** 2 > 0.2:
                hint = math.atan2(py - y, px - x)
        if n % 20 == 0:
            if (mode == 1 and Kmax == 0 and
                    (x - self.stuck_x) ** 2 + (y - self.stuck_y) ** 2 < 0.02 and
                    (px - x) ** 2 + (py - y) ** 2 > 0.3):
                a = self.rng.random() * TAU
                self.unstick_pt = (x + 1.2 * cos(a), y + 1.2 * sin(a))
                self.unstick_until = n + 9
            self.stuck_x = x
            self.stuck_y = y
        if n < self.unstick_until:
            px, py = self.unstick_pt
            mode = 1
        dd, dtn = self._desired(x, y, h, w, mode, px, py, holdb)
        hzn = [q for q in hz if (q[0] - x) ** 2 + (q[1] - y) ** 2 < 12.0]
        try:
            drive, turn = self._move(x, y, h, v, w, dd, dtn, thr, Kmax, hzn)
        except Exception:
            drive = dd
            turn = dtn
        fire = 0
        cr = 0
        try:
            fire, cr = self._aimfire(me, myid, obs, x, y, h, T, v, w, turn, E, tgt, hint, wp)
        except Exception:
            fire = 0
            cr = 0
        tw = 3.6 * turn
        for _ in (0, 1):
            dw = tw - w
            if dw > 1.33334:
                dw = 1.33334
            elif dw < -1.33334:
                dw = -1.33334
            w += dw
        self.w = w
        return {"drive": int(drive), "turn": int(turn), "turret": int(cr), "fire": int(fire)}

    # ------------------------------------------------------ calibration
    def _store_sh(self, shells):
        W = self.W
        NY = self.NY
        ps = []
        for s in shells:
            if len(ps) >= 6:
                break
            bl = s.get("bounces_left", 0)
            if bl <= 0:
                continue
            sx = s["x"]
            sy = s["y"]
            vx = s["vx"] * DT
            vy = s["vy"] * DT
            if (W[int(sx + vx) * NY + int(sy + vy)] or
                    W[int(sx + 2 * vx) * NY + int(sy + 2 * vy)]):
                ps.append((sx, sy, vx, vy, s.get("owner"), bl))
        self.prev_sh = ps

    def _cal_bounce(self, shells):
        W = self.W
        NY = self.NY
        for (sx, sy, vx, vy, own, bl) in self.prev_sh:
            cands = []
            for q in shells:
                if q.get("owner") == own and q.get("bounces_left") == bl - 1:
                    if abs(q["x"] - sx) < 0.7 and abs(q["y"] - sy) < 0.7:
                        cands.append(q)
            if not cands:
                continue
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
        n0, T0, d, fx, fy = self.fire_cal
        self.fire_cal = None
        if self.n != n0 + 1 or abs(d) < 0.03:
            return
        sx = 0.0
        sy = 0.0
        cnt = 0
        for s in shells:
            if s.get("owner") == myid and s.get("bounces_left", 0) >= 5:
                dx = s["x"] - fx
                dy = s["y"] - fy
                if dx * dx + dy * dy < 1.1:
                    sx += s["vx"]
                    sy += s["vy"]
                    cnt += 1
        if not cnt:
            return
        am = math.atan2(sy, sx)
        e0 = abs(_wrap(am - T0))
        e1 = abs(_wrap(am - T0 - d))
        if e0 < 0.015 and e0 < e1:
            self.fvotes[0] += 1
        elif e1 < 0.015 and e1 < e0:
            self.fvotes[1] += 1
        self.fmode = 1 if self.fvotes[1] >= self.fvotes[0] else 0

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
        ox = -dy / d * 0.36
        oy = dx / d * 0.36
        los = self._los
        return (los(x0, y0, x1, y1) and los(x0 + ox, y0 + oy, x1 + ox, y1 + oy) and
                los(x0 - ox, y0 - oy, x1 - ox, y1 - oy))

    def _bfs(self, start, blocked):
        NB = self.NB
        dist = [-1] * self.NN
        par = [-1] * self.NN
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
        return dist, par

    def _path_to(self, ct):
        d = self.dist[ct]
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

    def _mark(self, rec, x0, y0, x1, y1, m):
        occ = self.occ
        cm = self.cm
        NY = self.NY
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        ia = max(0, int(x0 - m))
        ib = min(self.NX - 1, int(x1 + m))
        ja = max(0, int(y0 - m))
        jb = min(NY - 1, int(y1 + m))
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

    def _trace(self, x, y, vx, vy, bl, maxk, tm):
        # returns (enemy index | -1 none | -2 self, step, bounces)
        occ = self.occ
        cm = self.cm
        NY = self.NY
        mode = self.bmode
        bounce = self._bounce
        bn = 0
        for k in range(1, maxk + 1):
            nx = x + vx
            ny = y + vy
            c = int(nx) * NY + int(ny)
            o = occ[c]
            if o:
                if o == 1:
                    if bl <= 0:
                        return (-1, k, bn)
                    bl -= 1
                    bn += 1
                    x, y, vx, vy = bounce(x, y, nx, ny, vx, vy, mode)
                    continue
                for tk in cm[c]:
                    f = (k if k < tk[4] else tk[4]) * tm
                    dx = tk[0] + tk[2] * f - nx
                    dy = tk[1] + tk[3] * f - ny
                    if dx * dx + dy * dy < tk[6]:
                        i = tk[5]
                        if i >= 0:
                            return (i, k, bn)
                        if bn > 0:
                            return (-2, k, bn)
            x = nx
            y = ny
        return (-1, maxk, bn)

    def _shot(self, a, mx, my, maxk):
        ca = math.cos(a)
        sa = math.sin(a)
        sx = mx + 0.4 * ca
        sy = my + 0.4 * sa
        if self.W[int(sx) * self.NY + int(sy)]:
            return (-3, 0, 0)
        return self._trace(sx, sy, ca * 0.2, sa * 0.2, 5, maxk, 1)

    def _tshell(self, sx, sy, vx, vy, bl, live, mx, my, thr, J):
        W = self.W
        NY = self.NY
        reach2 = self.reach2
        lim2 = self.lim2
        mode = self.bmode
        for j in range(1, J + 1):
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
            k = (j + 1) >> 1
            if d2 < reach2[k]:
                if live:
                    thr[k].append((sx, sy))
            elif d2 > lim2[k]:
                return

    def _tray(self, sx, sy, vx, vy, nsteps, j0, mx, my, thr):
        W = self.W
        NY = self.NY
        reach2 = self.reach2
        for j in range(j0 + 1, j0 + nsteps + 1):
            k = (j + 1) >> 1
            if k > KH:
                break
            sx += vx
            sy += vy
            if W[int(sx) * NY + int(sy)]:
                break
            dx = sx - mx
            dy = sy - my
            if dx * dx + dy * dy < reach2[k]:
                thr[k].append((sx, sy))

    def _beam(self, ex, ey, a, mx, my, hz):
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
            if dx * dx + dy * dy < 6.0:
                j += 1
                if j & 1:
                    hz.append((x, y, 0.2))

    def _threats(self, obs, shells, x, y, myid):
        thr = [[] for _ in range(KH + 3)]
        lim0 = self.lim2[0]
        ts = self._tshell
        tray = self._tray
        W = self.W
        NY = self.NY
        reach2 = self.reach2
        bm = self.bmode
        J = 2 * KH
        for s in shells:
            try:
                sx = s["x"]
                sy = s["y"]
                dx = sx - x
                dy = sy - y
                if dx * dx + dy * dy > lim0:
                    continue
                bl = s.get("bounces_left", 5)
                live = not (s.get("owner") == myid and bl >= 5)
                ts(sx, sy, s["vx"] * DT, s["vy"] * DT, bl, live, x, y, thr, J)
            except Exception:
                pass
        for f in obs.get("fragments") or ():
            try:
                fx = f["x"]
                fy = f["y"]
                if (fx - x) ** 2 + (fy - y) ** 2 > 30.0:
                    continue
                k = int((f.get("life_left", 0.6) or 0.0) / DT) + 1
                tray(fx, fy, f["vx"] * DT, f["vy"] * DT, k, 0, x, y, thr)
            except Exception:
                pass
        for f in obs.get("frags") or ():
            try:
                px = f["x"]
                py = f["y"]
                if (px - x) ** 2 + (py - y) ** 2 > 110.0:
                    continue
                vx = f["vx"] * DT
                vy = f["vy"] * DT
                nst = int((f.get("fuse_left", 1.1) or 0.0) / DT) + 1
                own = f.get("owner") == myid
                lim = nst if nst < J else J
                for j in range(1, lim + 1):
                    nx = px + vx
                    ny = py + vy
                    if W[int(nx) * NY + int(ny)]:
                        px, py, vx, vy = self._bounce(px, py, nx, ny, vx, vy, bm)
                        own = False
                    else:
                        px = nx
                        py = ny
                    if not own:
                        k = (j + 1) >> 1
                        if (px - x) ** 2 + (py - y) ** 2 < reach2[k]:
                            thr[k].append((px, py))
                if nst < J - 4 and (px - x) ** 2 + (py - y) ** 2 < 40.0:
                    for i in range(24):
                        a = i * (TAU / 24.0)
                        tray(px, py, 0.2 * math.cos(a), 0.2 * math.sin(a), 19, nst, x, y, thr)
            except Exception:
                pass
        for m in obs.get("missiles") or ():
            try:
                if m.get("owner") == myid and m.get("target", -1) != myid:
                    continue
                mx = m["x"]
                my = m["y"]
                if (mx - x) ** 2 + (my - y) ** 2 > 64.0:
                    continue
                ts(mx, my, m["vx"] * DT, m["vy"] * DT, 50, True, x, y, thr, 24)
            except Exception:
                pass
        Kmax = 0
        for k in range(KH, 0, -1):
            if thr[k]:
                Kmax = k
                break
        return thr, Kmax

    def _hazards(self, obs, tanks, x, y):
        hz = []
        blocked = []
        W = self.W
        NY = self.NY
        NX = self.NX
        for mn in obs.get("mines") or ():
            mx = mn["x"]
            my = mn["y"]
            if (mx - x) ** 2 + (my - y) ** 2 < 20.0:
                hz.append((mx, my, 0.95))
            ix = int(mx)
            iy = int(my)
            for a in (ix - 1, ix, ix + 1):
                for b in (iy - 1, iy, iy + 1):
                    if 0 < a < NX - 1 and 0 < b < NY - 1 and not W[a * NY + b]:
                        if (a + 0.5 - mx) ** 2 + (b + 0.5 - my) ** 2 < 0.9:
                            blocked.append(a * NY + b)
        for tk in tanks:
            if tk.get("alive", True) and tk.get("weapon") == "laser":
                self._beam(tk["x"], tk["y"], tk.get("turret", 0.0), x, y, hz)
        blocked.sort()
        return hz, blocked

    # ------------------------------------------------------- navigation
    def _nav(self, obs, me, x, y, E, tgt, wp):
        NY = self.NY
        dist = self.dist
        best = None
        bv = 0.0
        for it in obs.get("items") or ():
            ix = it["x"]
            iy = it["y"]
            c = int(ix) * NY + int(iy)
            pd = dist[c]
            if pd < 0 or pd >= 9000:
                continue
            ty = it.get("type")
            val = IVAL.get(ty, 4.0)
            if ty == "shield" and (me.get("shield", 0) or 0) > 6:
                val = 2.0
            if ty in ("frag", "mine") and wp in ("laser", "homing"):
                continue
            if pd / 2.3 > (it.get("time_left", 15) or 0) + 0.3:
                continue
            s = val * 1.6 - pd
            if s > bv:
                bv = s
                best = (c, ix, iy)
        if best is not None:
            path = self._path_to(best[0])
            if path:
                px, py = self._look(path, x, y, best[1], best[2])
                return 1, px, py, None
        if tgt is None:
            if self.wander is None or self.n % 90 == 0:
                self.wander = self.rng.choice(self.free)
            path = self._path_to(self.wander)
            if path:
                px, py = self._look(path, x, y, None, None)
                return 1, px, py, None
            return 1, x, y, None
        ex = tgt[0]
        ey = tgt[1]
        if tgt[10] < 6.0 and self._los(x, y, ex, ey):
            return 0, ex, ey, math.atan2(ey - y, ex - x)
        path = self._path_to(int(ex) * NY + int(ey))
        if not path:
            return 1, ex, ey, None
        px, py = self._look(path, x, y, ex, ey)
        return 1, px, py, None

    def _desired(self, x, y, h, w, mode, px, py, holdb):
        if mode == 0 and holdb is not None:
            eh = _wrap(holdb + PI * 0.5 - h)
            if eh > PI * 0.5:
                eh -= PI
            elif eh < -PI * 0.5:
                eh += PI
            e2 = eh - w * abs(w) * 0.0125
            turn = 1 if e2 > 0.08 else (-1 if e2 < -0.08 else 0)
            sd = self.strafe
            n = self.n
            if n >= self.strafe_until:
                if self.rng.random() < 0.7:
                    sd = -sd
                self.strafe_until = n + 8 + int(self.rng.random() * 20)
            W = self.W
            NY = self.NY
            ch = math.cos(h) * 0.95
            sh = math.sin(h) * 0.95
            if W[int(x + sd * ch) * NY + int(y + sd * sh)]:
                sd = -sd
                self.strafe = sd
                if W[int(x + sd * ch) * NY + int(y + sd * sh)]:
                    return 0, turn
            self.strafe = sd
            if abs(eh) > 0.9:
                return 0, turn
            return sd, turn
        dx = px - x
        dy = py - y
        d2 = dx * dx + dy * dy
        if d2 < 0.01:
            return 0, 0
        e = _wrap(math.atan2(dy, dx) - h)
        rev = False
        if abs(e) > 2.1 and d2 < 3.0:
            rev = True
            e = _wrap(e + PI)
        e2 = e - w * abs(w) * 0.0125
        turn = 1 if e2 > 0.06 else (-1 if e2 < -0.06 else 0)
        drive = 0
        if abs(e) < 0.85:
            drive = -1 if rev else 1
        return drive, turn

    # --------------------------------------------------------- dodging
    def _sim(self, x, y, h, v, w, d1, t1, m, d2, t2, K, thr, hz):
        W = self.W
        NY = self.NY
        cos = math.cos
        sin = math.sin
        sqrt = math.sqrt
        RR = R
        R1 = 1.0 - R
        hc = 0
        tv = 2.6 if d1 > 0 else (-1.82 if d1 < 0 else 0.0)
        tw = 3.6 * t1
        for k in range(1, K + 1):
            if k == m + 1:
                tv = 2.6 if d2 > 0 else (-1.82 if d2 < 0 else 0.0)
                tw = 3.6 * t2
            for _ in (0, 1):
                dv = tv - v
                if dv > 0.66667:
                    dv = 0.66667
                elif dv < -0.66667:
                    dv = -0.66667
                v += dv
                dw = tw - w
                if dw > 1.33334:
                    dw = 1.33334
                elif dw < -1.33334:
                    dw = -1.33334
                w += dw
                h += w * DT
                x += v * cos(h) * DT
                y += v * sin(h) * DT
            ix = int(x)
            iy = int(y)
            c = ix * NY + iy
            fx = x - ix
            fy = y - iy
            sx = 0
            sy = 0
            if fx < RR:
                if W[c - NY]:
                    x = ix + RR
                else:
                    sx = -1
            elif fx > R1:
                if W[c + NY]:
                    x = ix + R1
                else:
                    sx = 1
            if fy < RR:
                if W[c - 1]:
                    y = iy + RR
                else:
                    sy = -1
            elif fy > R1:
                if W[c + 1]:
                    y = iy + R1
                else:
                    sy = 1
            if sx and sy and W[c + sx * NY + sy]:
                cx = ix + (1 if sx > 0 else 0)
                cy = iy + (1 if sy > 0 else 0)
                dx = x - cx
                dy = y - cy
                q = dx * dx + dy * dy
                if 1e-9 < q < R2:
                    s = RR / sqrt(q)
                    x = cx + dx * s
                    y = cy + dy * s
            for p in thr[k]:
                dx = p[0] - x
                dy = p[1] - y
                if dx * dx + dy * dy < 0.26:
                    return k * 1000 - hc
            for p in hz:
                dx = p[0] - x
                dy = p[1] - y
                if dx * dx + dy * dy < p[2]:
                    hc += 1
                    break
        return (K + 1) * 1000 - hc

    def _move(self, x, y, h, v, w, dd, dtn, thr, K, hz):
        if K == 0 and not hz:
            self.plan = None
            return dd, dtn
        sim = self._sim
        if K < 6:
            K = 6
        K = min(K + 1, KH)
        clean = (K + 1) * 1000
        r = sim(x, y, h, v, w, dd, dtn, 99, 0, 0, K, thr, hz)
        if r == clean:
            self.plan = None
            return dd, dtn
        best = r
        ba = (dd, dtn)
        bp = None
        cands = sorted(CANDS, key=lambda a: abs(a[0] - dd) + 0.6 * abs(a[1] - dtn))
        for a in cands:
            if a[0] == dd and a[1] == dtn:
                continue
            r = sim(x, y, h, v, w, a[0], a[1], 99, 0, 0, K, thr, hz)
            if r == clean:
                self.plan = None
                return a
            if r > best:
                best = r
                ba = a
        if best > K * 1000:
            self.plan = None
            return ba
        pl = self.plan
        if pl is not None and pl[2] > 0:
            r = sim(x, y, h, v, w, pl[0], pl[1], pl[2], pl[3], pl[4], K, thr, hz)
            if r == clean:
                self.plan = (pl[0], pl[1], pl[2] - 1, pl[3], pl[4])
                return pl[0], pl[1]
        for a in cands:
            a0 = a[0]
            a1 = a[1]
            for b in ((0, 0), (-a0, 0), ((-a0 if a0 else 1), -a1)):
                if b[0] == a0 and b[1] == a1:
                    continue
                for m in (2, 5):
                    r = sim(x, y, h, v, w, a0, a1, m, b[0], b[1], K, thr, hz)
                    if r == clean:
                        self.plan = (a0, a1, m - 1, b[0], b[1])
                        return a
                    if r > best:
                        best = r
                        ba = a
                        bp = (a0, a1, m - 1, b[0], b[1])
        self.plan = bp
        return ba

    # ------------------------------------------------------ aim and fire
    def _aimfire(self, me, myid, obs, x, y, h, T, v, w, turn, E, tgt, hint, wp):
        n = self.n
        tw = 3.6 * turn
        dw = tw - w
        dw = 1.33334 if dw > 1.33334 else (-1.33334 if dw < -1.33334 else dw)
        w1 = w + dw
        dw = tw - w1
        dw = 1.33334 if dw > 1.33334 else (-1.33334 if dw < -1.33334 else dw)
        hd = (w1 + w1 + dw) * DT
        shot = self._shot
        angs = []
        leadt = None
        for e in E[:4]:
            if e[10] > 16.0 or not self._los(x, y, e[0], e[1]):
                continue
            tx = e[0]
            ty = e[1]
            for _ in (0, 1):
                k = (math.sqrt((tx - x) ** 2 + (ty - y) ** 2) - 0.4) * 5.0
                f = k if k < e[4] else e[4]
                if f < 0:
                    f = 0
                tx = e[0] + e[2] * f
                ty = e[1] + e[3] * f
            a = math.atan2(ty - y, tx - x)
            angs.append(a)
            if e is tgt:
                leadt = a
        b = self.best
        if b is not None:
            angs.append(b)
            angs.append(b + 0.025)
            angs.append(b - 0.025)
        si = self.scan_i
        for _ in range(9):
            si += 1
            angs.append((si * 2.399963) % TAU)
        self.scan_i = si
        best = None
        bs = 0.0
        if E:
            for a in angs:
                r = shot(a, x, y, 75)
                if r[0] >= 0:
                    s = E[r[0]][11] - 0.012 * r[1] - 0.25 * r[2] - 0.15 * abs(_wrap(a - T))
                    if s > bs:
                        bs = s
                        best = a
        self.best = best
        aim = best if best is not None else hint
        cr = 0
        if aim is not None:
            err = _wrap(aim - T) - hd
            cr = 1 if err > 0.133 else (-1 if err < -0.133 else 0)
        fire = 0
        if (me.get("reload", 1.0) or 0.0) > 1e-6 or not E:
            return 0, cr
        dstep = (w1 + 4.0 * cr) * DT
        fm = self.fmode
        A = T + fm * dstep
        mx = x
        my = y
        if fm:
            mx = x + v * math.cos(h) * DT
            my = y + v * math.sin(h) * DT
        if wp:
            return self._weapon(wp, obs, myid, A, mx, my, x, y, h, v, E), cr
        sl = me.get("shells_left", 10)
        if sl is None:
            sl = 10
        if sl <= 0:
            return 0, cr
        tri = (me.get("triple", 0) or 0) > 0
        rap = (me.get("rapid", 0) or 0) > 0
        r0 = shot(A, mx, my, 75)
        rm6 = shot(A - FAN, mx, my, 75)
        rp6 = shot(A + FAN, mx, my, 75)
        if tri:
            sets = ((1, (rm6, r0, rp6)),)
        else:
            rm3 = shot(A - FAN * 0.5, mx, my, 75)
            rp3 = shot(A + FAN * 0.5, mx, my, 75)
            sets = ((1, (r0,)), (2, (rm3, rp3)), (3, (rm6, r0, rp6)))
        brate = 0.0
        bn = 0
        for nsh, rs in sets:
            if nsh > sl:
                continue
            dm = {}
            bad = False
            for r in rs:
                if r[0] == -2 and r[1] < 55:
                    bad = True
                    break
                if r[0] >= 0:
                    k = r[1]
                    p = 1.0 if k <= 12 else 1.0 - (k - 12) * 0.011
                    if p < 0.3:
                        p = 0.3
                    dm[r[0]] = dm.get(r[0], 0.0) + p
            if bad or not dm:
                continue
            val = 0.0
            for i in dm:
                e = E[i]
                dv = dm[i]
                if e[8] > 0:
                    val += 0.35
                else:
                    hp = e[7] if e[7] > 0 else 1
                    val += (dv if dv < hp else hp) + (1.5 if dv >= hp - 0.05 else 0.0)
            rl = 0.5 if tri else 0.5 + (nsh - 1) * 0.625
            if rap:
                rl /= 3.0
            rate = val / (rl + 0.35)
            if rate > brate:
                brate = rate
                bn = nsh
        if brate >= 0.25:
            fire = bn
        elif (leadt is not None and r0[0] == -1 and sl >= 4 and tgt is not None and
              3.0 < tgt[10] < 10.0 and abs(_wrap(leadt - A)) < 0.1):
            fire = 1
        if fire:
            self.fire_cal = (n, T, dstep, x, y)
        return fire, cr

    def _weapon(self, wp, obs, myid, A, mx, my, x, y, h, v, E):
        W = self.W
        NY = self.NY
        ca = math.cos(A)
        sa = math.sin(A)
        sx = mx + 0.4 * ca
        sy = my + 0.4 * sa
        held = self.n - self.wp_since
        if wp == "mine":
            ch = math.cos(h)
            sh = math.sin(h)
            if W[int(x - 0.6 * ch) * NY + int(y - 0.6 * sh)]:
                return 0
            if W[int(x + 1.5 * ch) * NY + int(y + 1.5 * sh)]:
                return 0
            return 1 if (v > 0.5 or held > 30) else 0
        if W[int(sx) * NY + int(sy)]:
            return 0
        if wp == "laser":
            r = self._trace(sx, sy, ca * 0.2, sa * 0.2, 6, 300, 0)
            return 1 if r[0] >= 0 else 0
        if wp == "homing":
            for m in obs.get("missiles") or ():
                if m.get("owner") == myid:
                    return 0
            px = mx + 2.7 * ca
            py = my + 2.7 * sa
            if not self._los(mx, my, px, py):
                return 0
            lim = 4.8 if held < 90 else 5.5
            for e in E:
                if (e[0] - px) ** 2 + (e[1] - py) ** 2 < lim:
                    return 1
            return 0
        if wp == "frag":
            for f in obs.get("frags") or ():
                if f.get("owner") == myid:
                    return 0
            if not self._los(mx, my, mx + 4.9 * ca, my + 4.9 * sa):
                return 0
            r = self._shot(A, mx, my, 19)
            if r[0] >= 0 or r[0] == -2:
                return 0
            px = mx + 4.4 * ca
            py = my + 4.4 * sa
            for e in E:
                if (e[0] - px) ** 2 + (e[1] - py) ** 2 < 4.0 and e[10] > 3.0:
                    return 1
            return 0
        return 1
```

This version is far shorter than the one that got cut off, so the whole class fits in one block. I have not run it against the game engine.

- **Self-calibration:** two things the rules leave open are learned in-match: the exact position of a shell on a wall-contact step, and whether a shot leaves before or after that step's turret motion.
- **Simplifications:** fans are limited to 1–3 shells, and homing missiles are dodged as if they flew straight.