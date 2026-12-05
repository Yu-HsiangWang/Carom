import math
import random

TAU = 2 * math.pi
PI = math.pi
NC = 16
CA = [TAU * k / NC - PI for k in range(NC)]
CX = [math.cos(a) for a in CA]
CY = [math.sin(a) for a in CA]


def wrap(a):
    return (a + PI) % TAU - PI


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def sgn(v):
    return 1 if v > 0 else (-1 if v < 0 else 0)


def gf(t):
    if t <= 0.0:
        return 0.0
    return t * t / 0.8 if t < 0.4 else t - 0.2


GF = [gf(k * 0.05) for k in range(19)]


class Controller:
    def __init__(self):
        w = [[0] * 16 for _ in range(16)]
        for i in range(16):
            w[i][0] = w[i][15] = w[0][i] = w[15][i] = 1
        self.walls = w
        self.prev_h = None
        self.prev_tur = None
        self.prev_tcmd = 0
        self.carry = 1.0
        self.e_prev = None
        self.e_prev_t = -99
        self.e_vel = (0.0, 0.0)
        self.last_seen = None
        self.last_seen_t = -999
        self.strafe = random.choice((-1, 1))
        self.strafe_until = 0
        self.patrol = None
        self.patrol_until = 0
        self.field = None
        self.field_key = None
        self.hist = []
        self.move_cnt = 0
        self.escape_until = -1
        self.escape_dir = 0.0
        self.prev_cand = -1

    # ---------- geometry helpers ----------
    def wall_at(self, x, y):
        ix = int(math.floor(x))
        iy = int(math.floor(y))
        if ix < 0 or iy < 0 or ix > 15 or iy > 15:
            return True
        return self.walls[ix][iy] == 1

    def free(self, x, y, r):
        w = self.walls
        x0 = int(math.floor(x - r))
        x1 = int(math.floor(x + r))
        y0 = int(math.floor(y - r))
        y1 = int(math.floor(y + r))
        rr = r * r
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                if ix < 0 or iy < 0 or ix > 15 or iy > 15:
                    return False
                if w[ix][iy]:
                    cx = x if ix <= x <= ix + 1 else (ix if x < ix else ix + 1)
                    cy = y if iy <= y <= iy + 1 else (iy if y < iy else iy + 1)
                    if (x - cx) ** 2 + (y - cy) ** 2 < rr:
                        return False
        return True

    def clearance(self, x, y, dx, dy, maxd=1.5):
        s = 0.25
        while s <= maxd + 1e-9:
            if not self.free(x + dx * s, y + dy * s, 0.34):
                return s - 0.25
            s += 0.25
        return maxd

    def raycast(self, x, y, ang, maxd):
        dx = math.cos(ang)
        dy = math.sin(ang)
        s = 0.1
        while s < maxd:
            if self.wall_at(x + dx * s, y + dy * s):
                return s
            s += 0.1
        return maxd

    def line_clear(self, x, y, wx, wy, r=0.40):
        L = math.hypot(wx - x, wy - y)
        if L < 0.5:
            return True
        ux = (wx - x) / L
        uy = (wy - y) / L
        s = 0.5
        while s < L:
            if not self.free(x + ux * s, y + uy * s, r):
                return False
            s += 0.25
        return self.free(wx, wy, r)

    # ---------- navigation ----------
    def nearest_open(self, cx, cy):
        best = None
        bd = 1e9
        for ix in range(16):
            for iy in range(16):
                if not self.walls[ix][iy]:
                    d = (ix - cx) ** 2 + (iy - cy) ** 2
                    if d < bd:
                        bd = d
                        best = (ix, iy)
        return best or (8, 8)

    def make_field(self, tx, ty):
        key = (tx, ty)
        if self.field_key == key:
            return self.field
        w = self.walls
        dist = [[-1] * 16 for _ in range(16)]
        dist[tx][ty] = 0
        q = [(tx, ty)]
        i = 0
        while i < len(q):
            cx, cy = q[i]
            i += 1
            d = dist[cx][cy] + 1
            for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx = cx + ddx
                ny = cy + ddy
                if 0 <= nx < 16 and 0 <= ny < 16 and not w[nx][ny] and dist[nx][ny] < 0:
                    dist[nx][ny] = d
                    q.append((nx, ny))
        self.field = dist
        self.field_key = key
        return dist

    def path_angle(self, x, y, tx, ty):
        tcx = min(15, max(0, int(tx)))
        tcy = min(15, max(0, int(ty)))
        snapped = False
        if self.walls[tcx][tcy]:
            tcx, tcy = self.nearest_open(tcx, tcy)
            snapped = True
        f = self.make_field(tcx, tcy)
        cx = min(15, max(0, int(x)))
        cy = min(15, max(0, int(y)))
        if f[cx][cy] < 0:
            return math.atan2(ty - y, tx - x)
        path = []
        c = (cx, cy)
        for _ in range(10):
            d = f[c[0]][c[1]]
            if d == 0:
                break
            nxt = None
            for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx = c[0] + ddx
                ny = c[1] + ddy
                if 0 <= nx < 16 and 0 <= ny < 16 and 0 <= f[nx][ny] < d:
                    nxt = (nx, ny)
                    break
            if nxt is None:
                break
            c = nxt
            path.append(c)
        if not path:
            if snapped:
                return math.atan2(tcy + 0.5 - y, tcx + 0.5 - x)
            return math.atan2(ty - y, tx - x)
        wp = (path[0][0] + 0.5, path[0][1] + 0.5)
        for i in range(len(path) - 1, -1, -1):
            c = path[i]
            if f[c[0]][c[1]] == 0 and not snapped:
                cand = (tx, ty)
            else:
                cand = (c[0] + 0.5, c[1] + 0.5)
            if i == 0 or self.line_clear(x, y, cand[0], cand[1]):
                wp = cand
                break
        return math.atan2(wp[1] - y, wp[0] - x)

    def pick_patrol(self, x, y, zh):
        cells = []
        for ix in range(16):
            for iy in range(16):
                if (not self.walls[ix][iy] and abs(ix + 0.5 - 8) <= zh - 1.0
                        and abs(iy + 0.5 - 8) <= zh - 1.0):
                    cells.append((ix, iy))
        far = [c for c in cells if math.hypot(c[0] + 0.5 - x, c[1] + 0.5 - y) > 4.0]
        pool = far or cells or [(8, 8)]
        c = random.choice(pool)
        return (c[0] + 0.5, c[1] + 0.5)

    # ---------- shells ----------
    def shell_points(self, x, y, shells):
        pts = []
        for s in shells:
            sx, sy = s["x"], s["y"]
            vx, vy = s["vx"], s["vy"]
            b = s.get("bounces_left", 0)
            own = s.get("own", False)
            ok = (not own) or b == 0
            for k in range(1, 19):
                nx = sx + vx * 0.05
                ny = sy + vy * 0.05
                if self.wall_at(nx, ny):
                    if b > 0:
                        b -= 1
                        ok = True
                        hx = self.wall_at(nx, sy)
                        hy = self.wall_at(sx, ny)
                        if hx and not hy:
                            vx = -vx
                        elif hy and not hx:
                            vy = -vy
                        else:
                            vx = -vx
                            vy = -vy
                        nx, ny = sx, sy
                    else:
                        break
                sx, sy = nx, ny
                if ok and (sx - x) ** 2 + (sy - y) ** 2 < 12.25:
                    pts.append((k, sx, sy))
        return pts

    # ---------- aiming ----------
    def lead(self, x, y, ex, ey, vel):
        vx, vy = vel
        D = math.hypot(ex - x, ey - y)
        tt = D / 6.0
        px, py = ex, ey
        for _ in range(3):
            px = ex + vx * tt * 0.85
            py = ey + vy * tt * 0.85
            tt = math.hypot(px - x, py - y) / 6.0
        if self.wall_at(px, py):
            px = ex + vx * tt * 0.4
            py = ey + vy * tt * 0.4
            if self.wall_at(px, py):
                px, py = ex, ey
        return px, py

    # ---------- main ----------
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            return {"drive": 0, "turn": 0, "turret": 0, "fire": False}

    def _act(self, obs):
        me = obs["self"]
        t = obs["t"]
        dt = obs.get("dt", 1 / 15)
        if obs.get("walls") is not None:
            self.walls = [list(r) for r in obs["walls"]]
        x, y, h, tur = me["x"], me["y"], me["heading"], me["turret"]
        spd = me["speed"]
        if self.prev_h is None:
            w = 0.0
        else:
            dh = wrap(h - self.prev_h)
            w = clamp(dh / dt, -2.5, 2.5)
            if self.prev_tur is not None and abs(dh) > 0.03:
                resid = wrap(tur - self.prev_tur - self.prev_tcmd * 3.0 * dt)
                r = clamp(resid / dh, 0.0, 1.0)
                self.carry = 0.7 * self.carry + 0.3 * r
        self.prev_h = h
        self.prev_tur = tur

        enemy = obs["enemy"]
        if enemy is not None:
            ex, ey = enemy["x"], enemy["y"]
            if self.e_prev is not None and 0 < t - self.e_prev_t <= 3:
                g = t - self.e_prev_t
                nvx = (ex - self.e_prev[0]) / (g * dt)
                nvy = (ey - self.e_prev[1]) / (g * dt)
                self.e_vel = (0.5 * self.e_vel[0] + 0.5 * nvx, 0.5 * self.e_vel[1] + 0.5 * nvy)
                sp = math.hypot(*self.e_vel)
                if sp > 2.2:
                    self.e_vel = (self.e_vel[0] * 2.2 / sp, self.e_vel[1] * 2.2 / sp)
            else:
                self.e_vel = (0.0, 0.0)
            self.e_prev = (ex, ey)
            self.e_prev_t = t
            self.last_seen = (ex, ey)
            self.last_seen_t = t

        zh = obs.get("zone_half", 8.0)
        zeff = zh - 0.6
        out_now = max(abs(x - 8), abs(y - 8)) - zeff

        shells = obs.get("shells", [])
        pts = self.shell_points(x, y, shells)
        vpts = []
        if enemy is not None:
            dxe, dye = ex - x, ey - y
            De = math.hypot(dxe, dye)
            if De > 1.0:
                brg = math.atan2(-dye, -dxe)
                if abs(wrap(enemy.get("turret", 0.0) - brg)) < 0.3:
                    ta_ = enemy["turret"]
                    vs = [{"x": ex + 0.45 * math.cos(ta_), "y": ey + 0.45 * math.sin(ta_),
                           "vx": 6.0 * math.cos(ta_), "vy": 6.0 * math.sin(ta_),
                           "own": False, "bounces_left": 1}]
                    vpts = self.shell_points(x, y, vs)

        threat = bool(pts) or bool(vpts)

        # stuck detection
        self.hist.append((x, y))
        if len(self.hist) > 12:
            self.hist.pop(0)
        if (self.move_cnt >= 11 and len(self.hist) >= 12 and t >= self.escape_until
                and math.hypot(x - self.hist[0][0], y - self.hist[0][1]) < 0.3):
            self.escape_until = t + 10
            opts = [k for k in range(NC) if self.clearance(x, y, CX[k], CY[k], 1.2) >= 1.1]
            self.escape_dir = CA[random.choice(opts)] if opts else random.uniform(-PI, PI)
            self.move_cnt = 0
            self.strafe = -self.strafe

        # ---------- goal ----------
        combat = enemy is not None
        nav_ang = None
        if combat:
            dx, dy = ex - x, ey - y
            D = math.hypot(dx, dy) or 1e-6
            rx, ry = dx / D, dy / D
            tx_, ty_ = -ry, rx
            if t >= self.strafe_until:
                self.strafe = random.choice((-1, 1)) if random.random() < 0.3 else -self.strafe
                self.strafe_until = t + random.randint(8, 24)
            sa = math.atan2(ty_ * self.strafe, tx_ * self.strafe)
            if self.clearance(x, y, math.cos(sa), math.sin(sa), 1.2) < 0.9:
                self.strafe = -self.strafe
                self.strafe_until = t + random.randint(8, 24)
            P = 3.6
            wr = clamp((D - P) / 1.5, -1.0, 1.0)
            ws = 0.9 * (1 - 0.5 * abs(wr))
            gx = wr * rx + ws * self.strafe * tx_
            gy = wr * ry + ws * self.strafe * ty_
            gn = math.hypot(gx, gy) or 1.0
            gx /= gn
            gy /= gn
            stop_score = -0.3
        else:
            if self.last_seen is not None and math.hypot(self.last_seen[0] - x, self.last_seen[1] - y) < 1.0:
                self.last_seen = None
            if out_now > 0.0:
                target = (8.0, 8.0)
            elif self.last_seen is not None and t - self.last_seen_t < 225:
                target = self.last_seen
            else:
                if (self.patrol is None or t > self.patrol_until
                        or math.hypot(self.patrol[0] - x, self.patrol[1] - y) < 1.0
                        or abs(self.patrol[0] - 8) > zh - 0.8 or abs(self.patrol[1] - 8) > zh - 0.8):
                    self.patrol = self.pick_patrol(x, y, zh)
                    self.patrol_until = t + 120
                target = self.patrol
            nav_ang = self.path_angle(x, y, target[0], target[1])
            gx, gy = math.cos(nav_ang), math.sin(nav_ang)
            stop_score = -0.6
        if t < self.escape_until:
            gx, gy = math.cos(self.escape_dir), math.sin(self.escape_dir)

        # ---------- candidate evaluation ----------
        tp_w = 0.1 if threat else (0.3 if combat else 0.2)
        v0x = spd * math.cos(h)
        v0y = spd * math.sin(h)
        best = -1
        bsc = -1e9
        for k in range(NC + 1):
            if k == NC:
                dx = dy = 0.0
                vdx = vdy = 0.0
                gs = stop_score
                wp = 0.0
                px1, py1 = x, y
                tau = 0.0
                turnpen = 0.0
            else:
                dx, dy = CX[k], CY[k]
                gs = dx * gx + dy * gy
                e = wrap(CA[k] - h)
                if abs(e) <= PI / 2:
                    ee = e
                    vdm = 1.8
                else:
                    ee = wrap(e - PI)
                    vdm = 0.9
                vdx, vdy = dx * vdm, dy * vdm
                tau = abs(ee) / 2.5 * 0.7
                turnpen = tp_w * abs(ee) / (PI / 2)
                cl = self.clearance(x, y, dx, dy, 1.5)
                wp = 0.0
                if cl < 1.5:
                    wp = (1.5 - cl)
                    if cl < 0.5:
                        wp += 3.0
                px1, py1 = x + dx, y + dy
            danger = 0.0
            if pts or vpts:
                ax = vdx - v0x
                ay = vdy - v0y
                gg = [GF[max(0, int(round(j - tau / 0.05)))] if tau > 0 else GF[j] for j in range(19)]
                for lst, wt in ((pts, 1.0), (vpts, 0.5)):
                    if not lst:
                        continue
                    md2 = 1e9
                    for (j, sx, sy) in lst:
                        tt = j * 0.05
                        g = gg[j]
                        px = x + v0x * tt + ax * g - sx
                        py = y + v0y * tt + ay * g - sy
                        d2 = px * px + py * py
                        if d2 < md2:
                            md2 = d2
                    md = math.sqrt(md2)
                    dd = wt * clamp((0.95 - md) / 0.45, 0.0, 1.0)
                    if dd > danger:
                        danger = dd
            zo = max(abs(px1 - 8), abs(py1 - 8)) - zeff
            zp = 2.5 * clamp(zo, 0.0, 3.0)
            sc = gs - wp - 8.0 * danger - zp - turnpen
            if k == self.prev_cand:
                sc += 0.15
            if sc > bsc:
                bsc = sc
                best = k
        self.prev_cand = best

        # ---------- commands ----------
        drive = 0
        turn = 0
        lidar = obs.get("lidar") or []
        if best != NC:
            e = wrap(CA[best] - h)
            if abs(e) <= PI / 2:
                drive = 1
                turn = sgn(e) if abs(e) > 0.1 else 0
                if len(lidar) >= 32 and lidar[0] < 0.6:
                    drive = 0
            else:
                drive = -1
                e2 = wrap(e - PI)
                turn = sgn(e2) if abs(e2) > 0.1 else 0
                if len(lidar) >= 32 and lidar[16] < 0.6:
                    drive = 0
            if drive == 0 and turn == 0:
                turn = sgn(e) if abs(e) > 0.05 else 1
        if drive != 0:
            self.move_cnt += 1
        else:
            self.move_cnt = 0

        # predicted hull rotation this step
        target_w = turn * 2.5
        step_w = 10.0 * dt
        if target_w > w:
            wn = min(target_w, w + step_w)
        else:
            wn = max(target_w, w - step_w)
        drift = self.carry * wn * dt

        # ---------- turret ----------
        fire = False
        if enemy is not None:
            px, py = self.lead(x, y, ex, ey, self.e_vel)
            ta = math.atan2(py - y, px - x)
            err = wrap(ta - tur - drift)
            tcmd = sgn(err) if abs(err) > 0.1 else 0
            err_after = err - 0.2 * tcmd
            D = math.hypot(ex - x, ey - y)
            tol = clamp(math.atan2(0.38, max(D, 0.5)) + 0.04, 0.07, 0.24)
            if (me["reload"] < 0.07 and me.get("shells_left", 1) > 0
                    and abs(err) < tol and abs(err_after) < tol):
                L = self.raycast(x, y, tur, D + 1.0)
                if L >= D - 0.3:
                    fire = True
        else:
            if self.last_seen is not None and t - self.last_seen_t < 60:
                ta = math.atan2(self.last_seen[1] - y, self.last_seen[0] - x)
            elif nav_ang is not None:
                ta = nav_ang
            else:
                ta = h
            err = wrap(ta - tur - drift)
            tcmd = sgn(err) if abs(err) > 0.15 else 0

        self.prev_tcmd = tcmd
        return {"drive": drive, "turn": turn, "turret": tcmd, "fire": bool(fire)}
