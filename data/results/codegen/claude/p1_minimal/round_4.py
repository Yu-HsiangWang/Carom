import math
import random

PI = math.pi
TWO = 2 * PI


def wrap(a):
    return (a + PI) % TWO - PI


NC = 16
ANG = [k * TWO / NC for k in range(NC)]
COS = [math.cos(a) for a in ANG]
SIN = [math.sin(a) for a in ANG]
NB = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class Controller:
    def __init__(self):
        self.g = None
        self.rng = random.Random()
        self.ph = None
        self.pt = None
        self.pcmd = 0
        self.pdrive = 0
        self.err_rel = 0.0
        self.err_st = 0.0
        self.last_seen_t = -10 ** 6
        self.have_seen = False
        self.reached_last = False
        self.lx = 8.0
        self.ly = 8.0
        self.ev = (0.0, 0.0)
        self.espd = 0.0
        self.ew = 0.0
        self.ehd = 0.0
        self.strafe = self.rng.choice((-1, 1))
        self.flip_t = 0
        self.hist = []
        self.escape = 0
        self.esc_turn = 1
        self.esc_drive = -1
        self.prev_idx = -1
        self.fields = {}
        self.tgt = None
        self.tgt_t = 0
        self.center_cell = None
        self.last_a = 0.0

    # ---------------- grid helpers ----------------
    def build(self, w):
        g = []
        for ix in range(16):
            col = []
            for iy in range(16):
                try:
                    col.append(bool(w[ix][iy]))
                except Exception:
                    col.append(ix in (0, 15) or iy in (0, 15))
            g.append(col)
        self.g = g

    def default_grid(self):
        self.g = [[(ix in (0, 15) or iy in (0, 15)) for iy in range(16)] for ix in range(16)]

    def solid(self, ix, iy):
        if ix < 0 or iy < 0 or ix > 15 or iy > 15:
            return True
        return self.g[ix][iy]

    def hit(self, x, y, r):
        g = self.g
        x0 = int(math.floor(x - r))
        x1 = int(math.floor(x + r))
        y0 = int(math.floor(y - r))
        y1 = int(math.floor(y + r))
        rr = r * r
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                if ix < 0 or iy < 0 or ix > 15 or iy > 15 or g[ix][iy]:
                    cx = ix if x < ix else (ix + 1 if x > ix + 1 else x)
                    cy = iy if y < iy else (iy + 1 if y > iy + 1 else y)
                    if (x - cx) ** 2 + (y - cy) ** 2 < rr:
                        return True
        return False

    def clear(self, x, y, c, sn, L=1.2, step=0.2):
        r = 0.37
        if self.hit(x, y, r):
            r = 0.33
        s = step
        while s <= L + 1e-9:
            if self.hit(x + c * s, y + sn * s, r):
                return max(0.0, s - step)
            s += step
        return L

    def seg_clear(self, x, y, px, py):
        d = math.hypot(px - x, py - y)
        if d < 1e-6:
            return True
        r = 0.37
        if self.hit(x, y, r):
            r = 0.33
        n = int(d / 0.25) + 1
        for i in range(1, n + 1):
            f = i / n
            if self.hit(x + (px - x) * f, y + (py - y) * f, r):
                return False
        return True

    def nearest_free(self, px, py):
        best = (8, 8)
        bd = 1e9
        for ix in range(16):
            for iy in range(16):
                if not self.g[ix][iy]:
                    d = (ix + 0.5 - px) ** 2 + (iy + 0.5 - py) ** 2
                    if d < bd:
                        bd = d
                        best = (ix, iy)
        return best

    def cell_of(self, x, y):
        ix = min(15, max(0, int(x)))
        iy = min(15, max(0, int(y)))
        if self.g[ix][iy]:
            return self.nearest_free(x, y)
        return (ix, iy)

    def field(self, gx, gy):
        key = (gx, gy)
        D = self.fields.get(key)
        if D is not None:
            return D
        g = self.g
        D = [[-1] * 16 for _ in range(16)]
        D[gx][gy] = 0
        q = [(gx, gy)]
        i = 0
        while i < len(q):
            cx, cy = q[i]
            i += 1
            d = D[cx][cy]
            for dx, dy in NB:
                nx = cx + dx
                ny = cy + dy
                if nx < 0 or ny < 0 or nx > 15 or ny > 15:
                    continue
                if g[nx][ny] or D[nx][ny] >= 0:
                    continue
                if dx and dy and (g[cx + dx][cy] or g[cx][cy + dy]):
                    continue
                D[nx][ny] = d + 1
                q.append((nx, ny))
        if len(self.fields) > 40:
            self.fields.clear()
        self.fields[key] = D
        return D

    def path_angle(self, x, y, cell, pt):
        """returns (angle, arrived)"""
        D = self.field(cell[0], cell[1])
        cx = min(15, max(0, int(x)))
        cy = min(15, max(0, int(y)))
        direct = math.atan2(pt[1] - y, pt[0] - x)
        if D[cx][cy] < 0:
            return direct, False
        if D[cx][cy] == 0:
            return direct, True
        cur = (cx, cy)
        chosen = None
        g = self.g
        for _ in range(5):
            best = None
            bd = D[cur[0]][cur[1]]
            for dx, dy in NB:
                nx = cur[0] + dx
                ny = cur[1] + dy
                if nx < 0 or ny < 0 or nx > 15 or ny > 15 or g[nx][ny]:
                    continue
                if dx and dy and (g[cur[0] + dx][cur[1]] or g[cur[0]][cur[1] + dy]):
                    continue
                dd = D[nx][ny]
                if 0 <= dd < bd:
                    bd = dd
                    best = (nx, ny)
            if best is None:
                break
            cur = best
            px = cur[0] + 0.5
            py = cur[1] + 0.5
            if chosen is None or self.seg_clear(x, y, px, py):
                chosen = (px, py)
            else:
                break
            if bd == 0:
                break
        if chosen is None:
            return direct, False
        return math.atan2(chosen[1] - y, chosen[0] - x), False

    # ---------------- shells ----------------
    def shell_paths(self, shells, x, y, dt, H=16):
        paths = []
        for sh in shells:
            px = sh['x']
            py = sh['y']
            vx = sh['vx']
            vy = sh['vy']
            b = sh.get('bounces_left', 0)
            own = sh.get('own', False)
            active = not (own and b >= 1)
            pts = []
            near = False
            for k in range(1, H + 1):
                nx = px + vx * dt
                ny = py + vy * dt
                if self.solid(int(math.floor(nx)), int(math.floor(ny))):
                    if b <= 0:
                        break
                    b -= 1
                    sx = self.solid(int(math.floor(nx)), int(math.floor(py)))
                    sy = self.solid(int(math.floor(px)), int(math.floor(ny)))
                    if sx and not sy:
                        vx = -vx
                        nx = px
                    elif sy and not sx:
                        vy = -vy
                        ny = py
                    else:
                        vx = -vx
                        vy = -vy
                        nx = px
                        ny = py
                    if own:
                        active = True
                px = nx
                py = ny
                if active:
                    pts.append((k, px, py))
                    if (px - x) ** 2 + (py - y) ** 2 < 12.0:
                        near = True
            if near:
                paths.append(pts)
        return paths

    def bounce_back(self, x, y, a):
        """True if a shell fired along angle a would, after one bounce, pass near us."""
        c = math.cos(a)
        s = math.sin(a)
        step = 0.15
        L = 0.0
        px, py = x, y
        found = False
        nx = ny = 0.0
        while L < 15.0:
            nx = x + c * (L + step)
            ny = y + s * (L + step)
            if self.solid(int(math.floor(nx)), int(math.floor(ny))):
                found = True
                break
            px, py = nx, ny
            L += step
        if not found:
            return False
        sx = self.solid(int(math.floor(nx)), int(math.floor(py)))
        sy = self.solid(int(math.floor(px)), int(math.floor(ny)))
        vx, vy = c, s
        if sx and not sy:
            vx = -vx
        elif sy and not sx:
            vy = -vy
        else:
            vx = -vx
            vy = -vy
        rem = 15.0 - L
        l2 = 0.0
        qx, qy = px, py
        while l2 < rem:
            qx += vx * step
            qy += vy * step
            l2 += step
            if self.solid(int(math.floor(qx)), int(math.floor(qy))):
                break
            if (qx - x) ** 2 + (qy - y) ** 2 < 0.64:
                return True
        return False

    def predict(self, ex, ey, hd, spd, w, tt):
        """Predict enemy position after tt seconds (const speed, damped turn rate, wall-stopped)."""
        n = max(1, int(tt / 0.1) + 1)
        d = tt / n
        px, py = ex, ey
        for _ in range(n):
            hd += 0.5 * w * d
            nx = px + spd * math.cos(hd) * d
            ny = py + spd * math.sin(hd) * d
            hd += 0.5 * w * d
            if self.hit(nx, ny, 0.3):
                break
            px, py = nx, ny
        return px, py

    # ---------------- main ----------------
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            return {'drive': 0, 'turn': 0, 'turret': 0, 'fire': False}

    def _act(self, obs):
        if self.g is None:
            w = obs.get('walls')
            if w is not None:
                self.build(w)
            else:
                self.default_grid()
        t = obs['t']
        dt = obs.get('dt', 1.0 / 15)
        s = obs['self']
        x = s['x']
        y = s['y']
        h = s['heading']
        tu = s['turret']
        en = obs['enemy']
        my_hp = s.get('hp', 3)

        dh = wrap(h - self.ph) if self.ph is not None else 0.0
        omega = dh / dt

        # learn turret mode
        if self.pt is not None and abs(dh) > 0.04:
            dtu = wrap(tu - self.pt)
            er = abs(wrap(dtu - (self.pcmd * 0.2 + dh)))
            es = abs(wrap(dtu - self.pcmd * 0.2))
            self.err_rel = 0.9 * self.err_rel + er
            self.err_st = 0.9 * self.err_st + es
        rel = self.err_rel <= self.err_st

        vis = en is not None
        ex = ey = 0.0
        ehd = 0.0
        threatened = False
        if vis:
            ex = en['x']
            ey = en['y']
            try:
                ehd = float(en.get('heading', 0.0))
            except Exception:
                ehd = 0.0
            if self.last_seen_t == t - 1:
                rvx = (ex - self.lx) / dt
                rvy = (ey - self.ly) / dt
                hdx = math.cos(ehd)
                hdy = math.sin(ehd)
                sraw = rvx * hdx + rvy * hdy
                sraw = max(-1.2, min(2.2, sraw))
                self.espd = 0.5 * self.espd + 0.5 * sraw
                wraw = wrap(ehd - self.ehd) / dt
                wraw = max(-2.5, min(2.5, wraw))
                self.ew = 0.5 * self.ew + 0.5 * wraw
                if abs(self.espd) < 0.12:
                    self.espd = 0.0
                self.ev = (self.espd * hdx, self.espd * hdy)
            else:
                self.ev = (0.0, 0.0)
                self.espd = 0.0
                self.ew = 0.0
            self.ehd = ehd
            self.lx = ex
            self.ly = ey
            self.last_seen_t = t
            self.have_seen = True
            self.reached_last = False
            try:
                ang_to_me = math.atan2(y - ey, x - ex)
                if abs(wrap(en['turret'] - ang_to_me)) < 0.2:
                    threatened = True
            except Exception:
                pass

        if t >= self.flip_t:
            self.strafe = -self.strafe
            self.flip_t = t + self.rng.randint(6, 20)
        elif vis and threatened and self.rng.random() < 0.09:
            self.strafe = -self.strafe

        zh = obs.get('zone_half', 8.0)
        cheb = max(abs(x - 8), abs(y - 8))
        zone_crit = zh < 7.9 and cheb > zh - 1.0

        # ---- goal vector ----
        gvec = None
        tang = None
        if zone_crit:
            if self.center_cell is None:
                self.center_cell = self.nearest_free(8.0, 8.0)
            cc = self.center_cell
            a, arrived = self.path_angle(x, y, cc, (cc[0] + 0.5, cc[1] + 0.5))
            if not arrived:
                gvec = (math.cos(a), math.sin(a))
        elif vis:
            dx = x - ex
            dy = y - ey
            d = math.hypot(dx, dy)
            if d < 1e-6:
                d = 1e-6
            ux = dx / d
            uy = dy / d
            sg = self.strafe
            tang = (-uy * sg, ux * sg)
            D0 = 4.5 + (0.7 if en.get('hp', 3) > my_hp else 0.0)
            k = max(-1.0, min(1.0, (D0 - d) / 1.5))
            gx = tang[0] + k * ux
            gy = tang[1] + k * uy
            n = math.hypot(gx, gy)
            if n < 1e-6:
                gx, gy, n = tang[0], tang[1], 1.0
            gvec = (gx / n, gy / n)
        else:
            cell, pt = self.search_goal(t, x, y, zh)
            a, arrived = self.path_angle(x, y, cell, pt)
            if arrived:
                if self.have_seen and not self.reached_last and cell == self.cell_of(self.lx, self.ly) \
                        and t - self.last_seen_t < 100:
                    self.reached_last = True
                self.tgt = None
            gvec = (math.cos(a), math.sin(a))

        # ---- candidate evaluation ----
        paths = self.shell_paths(obs.get('shells', []), x, y, dt)
        best_i = NC
        best_sc = -1e9
        zone_on = zh < 7.9
        dodge_w = 7.5 if threatened else 6.0
        for i in range(NC + 1):
            if i < NC:
                c = COS[i]
                sn = SIN[i]
                a = ANG[i]
                clr = self.clear(x, y, c, sn)
                ef = wrap(a - h)
                fwd = abs(ef) <= PI / 2
                vmax = 2.0 if fwd else 1.0
                turn_ang = abs(ef) if fwd else PI - abs(ef)
                delay = max(0.0, turn_ang - 0.1) / 2.5
                sc = (c * gvec[0] + sn * gvec[1]) if gvec else 0.0
                sc -= 0.25 * turn_ang / (PI / 2)
                if not fwd:
                    sc -= 0.15
                if clr < 1.2:
                    sc -= 2.5 * (1.2 - clr) / 1.2
                if clr < 0.3:
                    sc -= 3.0
                if i == self.prev_idx:
                    sc += 0.15
                if zone_on:
                    exx = x + c
                    eyy = y + sn
                    if max(abs(exx - 8), abs(eyy - 8)) > zh - 0.4:
                        sc -= 1.5
            else:
                c = 0.0
                sn = 0.0
                clr = 0.0
                vmax = 0.0
                delay = 0.0
                sc = -0.4 if gvec else 0.2
            if paths:
                md2 = 9.0
                tacc = vmax * 0.25
                for pts in paths:
                    for (k, px, py) in pts:
                        te = k * dt - delay
                        if te <= 0 or vmax == 0.0:
                            dm = 0.0
                        elif te < tacc:
                            dm = 2 * te * te
                        else:
                            dm = vmax * tacc * 0.5 + vmax * (te - tacc)
                        if dm > clr:
                            dm = clr
                        mx = x + c * dm
                        my = y + sn * dm
                        d2 = (px - mx) ** 2 + (py - my) ** 2
                        if d2 < md2:
                            md2 = d2
                md = math.sqrt(md2)
                if md < 1.0:
                    sc -= dodge_w * min(1.0, (1.0 - md) / 0.4)
            if sc > best_sc:
                best_sc = sc
                best_i = i

        self.prev_idx = best_i
        drive = 0
        turn = 0
        e_t = 0.0
        if best_i < NC:
            a = ANG[best_i]
            self.last_a = a
            if tang is not None:
                dot = COS[best_i] * tang[0] + SIN[best_i] * tang[1]
                if dot < -0.2:
                    self.strafe = -self.strafe
            ef = wrap(a - h)
            if abs(ef) <= PI / 2:
                drive = 1
                e_t = ef
            else:
                drive = -1
                e_t = wrap(a - (h + PI))
            eff = e_t - omega * abs(omega) / 20.0
            if eff > 0.05:
                turn = 1
            elif eff < -0.05:
                turn = -1
            if abs(e_t) > 0.5:
                dxh = math.cos(h) * drive
                dyh = math.sin(h) * drive
                if self.clear(x, y, dxh, dyh, 0.5, 0.25) < 0.3:
                    drive = 0
        else:
            self.last_a = h

        # stuck detection
        self.hist.append((x, y))
        if len(self.hist) > 16:
            self.hist.pop(0)
        if self.escape <= 0 and len(self.hist) == 16 and self.pdrive != 0:
            if math.hypot(x - self.hist[0][0], y - self.hist[0][1]) < 0.12:
                fr = self.clear(x, y, math.cos(h), math.sin(h), 1.0)
                bk = self.clear(x, y, -math.cos(h), -math.sin(h), 1.0)
                self.esc_drive = 1 if fr >= bk else -1
                self.esc_turn = self.rng.choice((-1, 1))
                self.escape = 8
                self.strafe = -self.strafe
                self.hist = []
        if self.escape > 0:
            drive = self.esc_drive
            turn = self.esc_turn
            self.escape -= 1

        # ---- turret ----
        dist = 5.0
        if vis:
            rx = ex - x
            ry = ey - y
            dist = math.hypot(rx, ry)
            tt = dist / 6.0
            ax, ay = ex, ey
            moving = abs(self.espd) > 0.0
            for _ in range(4):
                tt = max(0.0, min(tt, 1.2))
                if moving:
                    ax, ay = self.predict(ex, ey, ehd, self.espd, self.ew * 0.5, tt)
                else:
                    ax, ay = ex, ey
                tt = math.hypot(ax - x, ay - y) / 6.0
            if self.solid(int(math.floor(ax)), int(math.floor(ay))):
                ax, ay = ex, ey
            desired = math.atan2(ay - y, ax - x)
            dist = math.hypot(ax - x, ay - y)
        else:
            if self.have_seen and t - self.last_seen_t < 60:
                desired = math.atan2(self.ly - y, self.lx - x)
            else:
                desired = self.last_a

        om_t = turn * 2.5
        d_om = max(-10 * dt, min(10 * dt, om_t - omega))
        hull_delta = 0.5 * (omega + omega + d_om) * dt
        base = tu + (hull_delta if rel else 0.0)
        tcmd = 0
        be = abs(wrap(desired - base))
        for cmd in (-1, 1):
            er = abs(wrap(desired - (base + cmd * 0.2)))
            if er < be - 1e-9:
                be = er
                tcmd = cmd
        pred_err = be

        fire = False
        if vis and s.get('shells_left', 0) > 0 and s.get('reload', 0.0) <= 0.02:
            cur = abs(wrap(desired - tu))
            tol = math.atan2(0.42, max(dist, 0.5))
            if min(cur, pred_err) < tol and max(cur, pred_err) < 2 * tol:
                fire = True
                if dist > 3.5:
                    try:
                        if self.bounce_back(x, y, tu):
                            fire = False
                    except Exception:
                        pass

        self.ph = h
        self.pt = tu
        self.pcmd = tcmd
        self.pdrive = drive
        return {'drive': int(drive), 'turn': int(turn), 'turret': int(tcmd), 'fire': bool(fire)}

    def search_goal(self, t, x, y, zh):
        recent = self.have_seen and (not self.reached_last) and (t - self.last_seen_t < 100)
        if recent:
            cell = self.cell_of(self.lx, self.ly)
            if self.cell_of(x, y) == cell:
                self.reached_last = True
            else:
                return cell, (cell[0] + 0.5, cell[1] + 0.5)
        me = self.cell_of(x, y)
        if self.tgt is None or self.tgt == me or t - self.tgt_t > 100:
            lim = max(zh - 1.0, 1.0)
            best = None
            bd = -1
            for _ in range(8):
                ix = self.rng.randint(1, 14)
                iy = self.rng.randint(1, 14)
                if self.g[ix][iy]:
                    continue
                if abs(ix + 0.5 - 8) > lim or abs(iy + 0.5 - 8) > lim:
                    continue
                d = (ix + 0.5 - x) ** 2 + (iy + 0.5 - y) ** 2
                if d > bd:
                    bd = d
                    best = (ix, iy)
            if best is None:
                if self.center_cell is None:
                    self.center_cell = self.nearest_free(8.0, 8.0)
                best = self.center_cell
            self.tgt = best
            self.tgt_t = t
        c = self.tgt
        return c, (c[0] + 0.5, c[1] + 0.5)
