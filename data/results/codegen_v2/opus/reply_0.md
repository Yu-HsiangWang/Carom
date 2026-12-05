Notes:
- **Unknown engine details.** The rules leave some details open: whether a shot uses the turret angle before or after the step's rotation, and the exact wall push-out. Where a guess was needed I took a conservative one. When firing, the turret counter-rotates against the hull so the angle stays steady through the step.
- **Untested.** I have not run this against the real engine or timed it. The speed figures are design estimates.
- **Speed limits.** The 81-plan dodge search only runs when a threat could actually reach the tank. Turret aiming scans 8 new angles per step in a rotating sweep, plus a few chosen ones. Distance maps are cached per cell and pre-filled while the tank is dead.

```python
# TankLeague Arena controller.
# Design:
#  * Map: wall grid copied at step 0; 8-neighbour Dijkstra distance fields
#    (bucket queue, small penalty next to walls), computed lazily and cached
#    per goal cell; warmed up while dead.
#  * Threats: every shell / fragment / frag / missile that can reach us within
#    ~1.07 s is simulated at 30 Hz with the bounce rules (own shells count only
#    after a bounce). Frag bursts become expanding rings; armed mines and
#    enemy laser beams are danger zones.
#  * Movement: 9 first actions x up to 9 second actions (switch after 3
#    decisions) simulated with the tank's speed/turn-rate limits and wall
#    push-out, scored by damage risk, then path progress to the goal (item,
#    target band ~4.5 m, flee from missile), fire-line exposure, crowding and
#    turret alignment.
#  * Shooting: enemies predicted under 4 behaviours (keep going, full ahead,
#    stop, reverse). Shell paths incl. ricochets are scored per angle; a
#    rotating sweep plus lead angles picks where to point; at reload 0 we
#    pick 1/2/3/5-shell fans by expected kills minus reload cost and self-hit
#    risk. Laser: reflected beam test. Homing: only when an enemy will be
#    nearer to the missile. Frag: burst value. Mine: drop while fleeing.
import math
import random

SUB = 1.0 / 30.0
DT = 1.0 / 15.0
ACC = 20.0 * SUB
WACC = 40.0 * SUB
VF = 2.6
VB = 1.82
WMAX = 3.6
TUR_SUB = 4.0 * SUB
TUR_STEP = 4.0 * DT
FAN = math.radians(6.0)
TAU = 2.0 * math.pi
BIG = 1 << 30
HW = (0.4, 0.2, 0.2, 0.2)
ACTS = ((1, 0), (1, 1), (1, -1), (0, 0), (0, 1), (0, -1), (-1, 0), (-1, 1), (-1, -1))
QUIET2 = ((1, 0), (0, 0), (-1, 0))
ITEMV = {"laser": 3.0, "homing": 2.2, "frag": 1.6, "mine": 0.8,
         "shield": 2.0, "rapid": 1.3, "triple": 1.6}
WEAPON_SET = ("laser", "homing", "frag", "mine")
NBINS = 72
BINW = TAU / NBINS


def wrap(a):
    return math.remainder(a, TAU)


def approach(a, b, d):
    if b > a + d:
        return a + d
    if b < a - d:
        return a - d
    return b


def seg_d2(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 > 1e-12:
        t = ((px - ax) * dx + (py - ay) * dy) / l2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        ex = ax + dx * t - px
        ey = ay + dy * t - py
    else:
        ex = ax - px
        ey = ay - py
    return ex * ex + ey * ey


class Controller:
    def __init__(self):
        self.W = None
        self.N = 33
        self.adj = None
        self.free_cells = []
        self.center_cell = 0
        self.fields = {}
        self.corner_cache = {}
        self.head_prev = {}
        self.omega_est = {}
        self.alive_prev = {}
        self.spawn_step = {}
        self.my_w = 0.0
        self.pred_avg_w = 0.0
        self.prev_h = None
        self.bins = [(0.0, -1000)] * NBINS
        self.bin_mode = None
        self.sweep = 0
        self.target = -1
        self.prev_act = (1, 0)
        self.weapon_t0 = 0
        self.last_weapon = None
        self.stuck_n = 0
        self.unstick = 0
        self.unstick_act = (-1, 1)
        self.warm_idx = 0
        self.rng = random.Random(12345)
        self.last_alpha = None

    # ------------------------------------------------------------------ map
    def init_map(self, walls):
        N = len(walls)
        self.N = N
        W = [1] * (N * N)
        for ix in range(N):
            col = walls[ix]
            for iy in range(min(N, len(col))):
                W[ix * N + iy] = 1 if col[iy] else 0
        for i in range(N):
            W[i * N] = 1
            W[i * N + N - 1] = 1
            W[i] = 1
            W[(N - 1) * N + i] = 1
        self.W = W
        adj = [0] * (N * N)
        for ix in range(1, N - 1):
            for iy in range(1, N - 1):
                i = ix * N + iy
                if not W[i] and (W[i - 1] or W[i + 1] or W[i - N] or W[i + N]):
                    adj[i] = 1
        self.adj = adj
        self.free_cells = [i for i in range(N * N) if not W[i]]
        c = N / 2.0
        best = None
        bd = 1e9
        for i in self.free_cells:
            x = i // N + 0.5
            y = i % N + 0.5
            d = (x - c) ** 2 + (y - c) ** 2 + 0.5 * adj[i]
            if d < bd:
                bd = d
                best = i
        self.center_cell = best if best is not None else 0

    def cell(self, x, y):
        N = self.N
        W = self.W
        ix = int(x)
        iy = int(y)
        if ix < 0:
            ix = 0
        elif ix > N - 1:
            ix = N - 1
        if iy < 0:
            iy = 0
        elif iy > N - 1:
            iy = N - 1
        i = ix * N + iy
        if W[i]:
            best = None
            bd = 99.0
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    jx = ix + ox
                    jy = iy + oy
                    if 0 <= jx < N and 0 <= jy < N and not W[jx * N + jy]:
                        d = (x - jx - 0.5) ** 2 + (y - jy - 0.5) ** 2
                        if d < bd:
                            bd = d
                            best = jx * N + jy
            if best is not None:
                i = best
        return i

    def field(self, gi):
        f = self.fields.get(gi)
        if f is not None:
            return f
        N = self.N
        W = self.W
        adj = self.adj
        dist = [BIG] * (N * N)
        if W[gi]:
            self.fields[gi] = dist
            return dist
        dist[gi] = 0
        buckets = [[gi]]
        orth = (N, -N, 1, -1)
        diag = ((N + 1, N, 1), (N - 1, N, -1), (-N + 1, -N, 1), (-N - 1, -N, -1))
        b = 0
        while b < len(buckets):
            for i in buckets[b]:
                if dist[i] != b:
                    continue
                for o in orth:
                    j = i + o
                    if W[j]:
                        continue
                    nd = b + 2 + adj[j]
                    if nd < dist[j]:
                        dist[j] = nd
                        while len(buckets) <= nd:
                            buckets.append([])
                        buckets[nd].append(j)
                for (o, o1, o2) in diag:
                    j = i + o
                    if W[j] or W[i + o1] or W[i + o2]:
                        continue
                    nd = b + 3 + adj[j]
                    if nd < dist[j]:
                        dist[j] = nd
                        while len(buckets) <= nd:
                            buckets.append([])
                        buckets[nd].append(j)
            b += 1
        self.fields[gi] = dist
        return dist

    def warm(self):
        if self.W is None:
            return
        fc = self.free_cells
        n = 0
        while n < 2 and self.warm_idx < len(fc):
            i = fc[self.warm_idx]
            self.warm_idx += 1
            if i not in self.fields:
                self.field(i)
                n += 1

    def est(self, f, x, y, gi, gx, gy):
        W = self.W
        N = self.N
        cx = int(x)
        cy = int(y)
        best = 1e9
        hyp = math.hypot
        for ox in (-1, 0, 1):
            ix = cx + ox
            if ix <= 0 or ix >= N - 1:
                continue
            for oy in (-1, 0, 1):
                iy = cy + oy
                if iy <= 0 or iy >= N - 1:
                    continue
                j = ix * N + iy
                if W[j]:
                    continue
                if ox and oy and (W[ix * N + cy] or W[cx * N + iy]):
                    continue
                dv = f[j]
                if dv >= BIG:
                    continue
                if j == gi:
                    val = hyp(x - gx, y - gy)
                else:
                    val = dv * 0.5 + hyp(x - ix - 0.5, y - iy - 0.5)
                if val < best:
                    best = val
        return best if best < 1e9 else 50.0

    def los(self, x0, y0, x1, y1):
        W = self.W
        N = self.N
        dx = x1 - x0
        dy = y1 - y0
        d = math.hypot(dx, dy)
        n = int(d / 0.2) + 1
        sx = dx / n
        sy = dy / n
        x = x0
        y = y0
        for _ in range(1, n):
            x += sx
            y += sy
            if W[int(x) * N + int(y)]:
                return False
        return True

    def corner_point(self, mx, my, tx, ty):
        if self.los(mx, my, tx, ty):
            return tx, ty, True
        N = self.N
        W = self.W
        ci = self.cell(mx, my)
        ti = self.cell(tx, ty)
        key = ci * 4096 + ti
        r = self.corner_cache.get(key)
        if r is not None:
            return r[0], r[1], False
        f = self.field(ti)
        i = ci
        vis = None
        cxm = ci // N + 0.5
        cym = ci % N + 0.5
        for _ in range(16):
            if f[i] == 0:
                break
            bi = i
            bv = f[i]
            for o in (N, -N, 1, -1, N + 1, N - 1, -N + 1, -N - 1):
                j = i + o
                if not W[j] and f[j] < bv:
                    bv = f[j]
                    bi = j
            if bi == i:
                break
            i = bi
            px = i // N + 0.5
            py = i % N + 0.5
            if self.los(cxm, cym, px, py):
                vis = (px, py)
        if vis is None:
            vis = (tx, ty)
        self.corner_cache[key] = vis
        return vis[0], vis[1], False

    # -------------------------------------------------------------- physics
    def sim_shell(self, x, y, vx, vy, bl, n, stop=False):
        W = self.W
        N = self.N
        h = SUB
        pts = [(x, y)]
        bnc = [0]
        nb = 0
        for _ in range(n):
            nx = x + vx * h
            ny = y + vy * h
            ncx = int(nx)
            ncy = int(ny)
            if W[ncx * N + ncy]:
                if stop or bl <= 0:
                    break
                cx = int(x)
                cy = int(y)
                fx = False
                fy = False
                if ncx != cx and ncy != cy:
                    wx = W[ncx * N + cy]
                    wy = W[cx * N + ncy]
                    if wx and not wy:
                        fx = True
                    elif wy and not wx:
                        fy = True
                    else:
                        fx = True
                        fy = True
                elif ncx != cx:
                    fx = True
                elif ncy != cy:
                    fy = True
                else:
                    break
                if fx:
                    b = ncx if ncx > cx else cx
                    nx = 2 * b - nx
                    vx = -vx
                if fy:
                    b = ncy if ncy > cy else cy
                    ny = 2 * b - ny
                    vy = -vy
                if W[int(nx) * N + int(ny)]:
                    nx = x
                    ny = y
                bl -= 1
                nb += 1
            x = nx
            y = ny
            pts.append((x, y))
            bnc.append(nb)
        return pts, bnc

    def beam(self, x, y, a, maxlen=60.0, maxref=6):
        W = self.W
        N = self.N
        dx = math.cos(a)
        dy = math.sin(a)
        segs = []
        rem = maxlen
        nref = 0
        guard = 0
        while rem > 1e-6 and guard < 12:
            guard += 1
            cx = int(x)
            cy = int(y)
            if W[cx * N + cy]:
                break
            sx = 1 if dx > 0 else -1
            sy = 1 if dy > 0 else -1
            if abs(dx) > 1e-12:
                tx = ((cx + 1 - x) / dx) if dx > 0 else ((cx - x) / dx)
                tdx = abs(1.0 / dx)
            else:
                tx = 1e18
                tdx = 1e18
            if abs(dy) > 1e-12:
                ty = ((cy + 1 - y) / dy) if dy > 0 else ((cy - y) / dy)
                tdy = abs(1.0 / dy)
            else:
                ty = 1e18
                tdy = 1e18
            fx = False
            fy = False
            tt = rem
            inner = 0
            while inner < 400:
                inner += 1
                if tx < ty - 1e-12:
                    if tx >= rem:
                        break
                    if W[(cx + sx) * N + cy]:
                        tt = tx
                        fx = True
                        break
                    cx += sx
                    tx += tdx
                elif ty < tx - 1e-12:
                    if ty >= rem:
                        break
                    if W[cx * N + cy + sy]:
                        tt = ty
                        fy = True
                        break
                    cy += sy
                    ty += tdy
                else:
                    if tx >= rem:
                        break
                    wx = W[(cx + sx) * N + cy]
                    wy = W[cx * N + cy + sy]
                    wd = W[(cx + sx) * N + cy + sy]
                    if wx or wy or wd:
                        tt = tx
                        if wx and not wy:
                            fx = True
                        elif wy and not wx:
                            fy = True
                        else:
                            fx = True
                            fy = True
                        break
                    cx += sx
                    cy += sy
                    tx += tdx
                    ty += tdy
            ex = x + dx * tt
            ey = y + dy * tt
            segs.append((x, y, ex, ey))
            rem -= tt
            if not (fx or fy):
                break
            nref += 1
            if nref > maxref:
                break
            if fx:
                dx = -dx
            if fy:
                dy = -dy
            x = ex + dx * 1e-6
            y = ey + dy * 1e-6
        return segs

    def beam_first(self, segs, tl, myid):
        for (ax, ay, bx, by) in segs:
            dx = bx - ax
            dy = by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-12:
                continue
            best = None
            bs = 1e9
            for (i, px, py) in tl:
                tq = ((px - ax) * dx + (py - ay) * dy) / l2
                if tq < -0.5 or tq > 1.5:
                    continue
                tc = 0.0 if tq < 0.0 else (1.0 if tq > 1.0 else tq)
                ex = ax + dx * tc - px
                ey = ay + dy * tc - py
                d2 = ex * ex + ey * ey
                rr = 0.1764 if i == myid else 0.1024
                if d2 < rr and tq < bs:
                    bs = tq
                    best = i
            if best is not None:
                return best
        return None

    def push(self, x, y):
        W = self.W
        N = self.N
        cx = int(x)
        cy = int(y)
        fx = x - cx
        fy = y - cy
        b = cx * N + cy
        if W[b]:
            return x, y
        r = 0.35
        if fx < r and W[b - N]:
            x = cx + r
            fx = r
        elif fx > 1 - r and W[b + N]:
            x = cx + 1 - r
            fx = 1 - r
        if fy < r and W[b - 1]:
            y = cy + r
            fy = r
        elif fy > 1 - r and W[b + 1]:
            y = cy + 1 - r
            fy = 1 - r
        if fx < r:
            px = cx
            bx = b - N
        elif fx > 1 - r:
            px = cx + 1
            bx = b + N
        else:
            return x, y
        if fy < r:
            py = cy
            bb = bx - 1
        elif fy > 1 - r:
            py = cy + 1
            bb = bx + 1
        else:
            return x, y
        if W[bb]:
            dx = x - px
            dy = y - py
            d = math.sqrt(dx * dx + dy * dy)
            if d < r:
                if d < 1e-6:
                    return x, y
                x = px + dx / d * r
                y = py + dy / d * r
        return x, y

    # ------------------------------------------------------------- tracking
    def track(self, tanks, t):
        for e in tanks:
            i = e.get("id")
            al = bool(e.get("alive", True))
            if al and not self.alive_prev.get(i, True):
                self.spawn_step[i] = t
            self.alive_prev[i] = al
            h = e.get("heading", 0.0) or 0.0
            ph = self.head_prev.get(i)
            if al and ph is not None:
                self.omega_est[i] = wrap(h - ph) / DT
            else:
                self.omega_est[i] = 0.0
            self.head_prev[i] = h if al else None

    def predict(self, e, K):
        W = self.W
        N = self.N
        ex = e["x"]
        ey = e["y"]
        eh = e.get("heading", 0.0) or 0.0
        ev = e.get("speed", 0.0) or 0.0
        ew = self.omega_est.get(e.get("id"), 0.0)
        if ew > WMAX:
            ew = WMAX
        elif ew < -WMAX:
            ew = -WMAX
        out = []
        cos = math.cos
        sin = math.sin
        for mode in range(4):
            x = ex
            y = ey
            h = eh
            v = ev
            if mode == 0:
                vt = ev
                w = ew
            elif mode == 1:
                vt = VF
                w = 0.0
            elif mode == 2:
                vt = 0.0
                w = 0.0
            else:
                vt = -VB
                w = 0.0
            c = cos(h)
            s = sin(h)
            lst = [(x, y)]
            frozen = False
            for k in range(K):
                if not frozen:
                    dv = vt - v
                    if dv > 1.333:
                        v += 1.333
                    elif dv < -1.333:
                        v -= 1.333
                    else:
                        v = vt
                    if w != 0.0:
                        h += w * DT
                        c = cos(h)
                        s = sin(h)
                        if k >= 8:
                            w = 0.0
                    nx = x + v * c * DT
                    ny = y + v * s * DT
                    if v > 0.01:
                        px = nx + c * 0.36
                        py = ny + s * 0.36
                    elif v < -0.01:
                        px = nx - c * 0.36
                        py = ny - s * 0.36
                    else:
                        px = nx
                        py = ny
                    if W[int(px) * N + int(py)]:
                        frozen = True
                    else:
                        x = nx
                        y = ny
                lst.append((x, y))
            out.append(lst)
        return out

    def lead_angle(self, mx, my, e, spd):
        ex = e["x"]
        ey = e["y"]
        h = e.get("heading", 0.0) or 0.0
        v = e.get("speed", 0.0) or 0.0
        vx = v * math.cos(h)
        vy = v * math.sin(h)
        t = math.hypot(ex - mx, ey - my) / spd
        px = ex
        py = ey
        for _ in range(3):
            px = ex + vx * t
            py = ey + vy * t
            t = math.hypot(px - mx, py - my) / spd
        return math.atan2(py - my, px - mx)

    # ------------------------------------------------------------- shooting
    def shell_hits(self, ox, oy, a, preds, K, mx, my):
        W = self.W
        N = self.N
        c = math.cos(a)
        s = math.sin(a)
        x0 = ox + 0.4 * c
        y0 = oy + 0.4 * s
        if W[int(x0) * N + int(y0)]:
            return None
        pts, bnc = self.sim_shell(x0, y0, 6.0 * c, 6.0 * s, 5, 2 * K)
        L = len(pts)
        res = []
        done = set()
        selfk = None
        npred = len(preds)
        for k in range(1, K + 1):
            j = 2 * k
            if j >= L:
                break
            ax, ay = pts[j - 2]
            bx, by = pts[j]
            qx = (ax + bx) * 0.5
            qy = (ay + by) * 0.5
            r = 2.6 * k * DT + 0.9
            for ei in range(npred):
                ex, ey, hy = preds[ei]
                if qx - ex > r or ex - qx > r or qy - ey > r or ey - qy > r:
                    continue
                for hi in range(4):
                    key = ei * 4 + hi
                    if key in done:
                        continue
                    px, py = hy[hi][k]
                    if seg_d2(px, py, ax, ay, bx, by) < 0.1225:
                        done.add(key)
                        res.append((ei, hi, k))
            if selfk is None and bnc[j] > 0:
                if seg_d2(mx, my, ax, ay, bx, by) < 0.3:
                    selfk = k
        return (res, selfk)

    def fan_value(self, rs, meta):
        cnt = {}
        pen = 0.0
        for r in rs:
            if r is None:
                continue
            res, selfk = r
            for (ei, hi, k) in res:
                key = ei * 4 + hi
                cc = cnt.get(key)
                if cc is None:
                    cnt[key] = [1, k]
                else:
                    cc[0] += 1
                    if k < cc[1]:
                        cc[1] = k
            if selfk is not None:
                pen += 1.0 if selfk * DT < 0.8 else 0.35
        val = 0.0
        for key, cc in cnt.items():
            n = cc[0]
            k = cc[1]
            ei = key >> 2
            hi = key & 3
            ehp, esh, ed = meta[ei]
            if esh:
                g = 0.2
            elif n >= ehp:
                g = 1.0
            else:
                g = 0.4
            val += HW[hi] * g * ed / (1.0 + 0.6 * k * DT)
        return val - pen

    def frag_val(self, mx, my, a, preds, meta):
        W = self.W
        N = self.N
        c = math.cos(a)
        s = math.sin(a)
        x0 = mx + 0.4 * c
        y0 = my + 0.4 * s
        if W[int(x0) * N + int(y0)]:
            return -1.0
        pts, _ = self.sim_shell(x0, y0, 4.0 * c, 4.0 * s, 99, 33)
        bx, by = pts[-1]
        tb = (len(pts) - 1) * SUB
        direct = None
        for j in range(2, len(pts), 2):
            k = j // 2
            ax, ay = pts[j - 2]
            cx, cy = pts[j]
            for ei in range(len(preds)):
                hy0 = preds[ei][2][0]
                px, py = hy0[min(k, len(hy0) - 1)]
                if seg_d2(px, py, ax, ay, cx, cy) < 0.1225:
                    direct = ei
                    bx, by = cx, cy
                    tb = j * SUB
                    break
            if direct is not None:
                break
        val = 0.0
        kb = int(tb / DT) + 3
        for ei in range(len(preds)):
            hy0 = preds[ei][2][0]
            px, py = hy0[min(kb, len(hy0) - 1)]
            d = math.hypot(px - bx, py - by)
            ehp, esh, ed = meta[ei]
            if ei == direct:
                val += ed * (1.0 if not esh else 0.3)
            elif d < 3.3 and self.los(bx, by, px, py):
                p = 1.0 if d < 1.0 else max(0.0, (3.3 - d) / 3.3)
                val += ed * p * (1.0 if (ehp <= 1 and not esh) else 0.5)
        dme = math.hypot(bx - mx, by - my)
        if dme < 3.8 and self.los(bx, by, mx, my):
            val -= 1.5 if dme < 2.0 else 0.4
        return val

    def homing_ok(self, mx, my, a, others):
        W = self.W
        N = self.N
        c = math.cos(a)
        s = math.sin(a)
        x0 = mx + 0.4 * c
        y0 = my + 0.4 * s
        if W[int(x0) * N + int(y0)]:
            return False
        pts, _ = self.sim_shell(x0, y0, 4.5 * c, 4.5 * s, 99, 15)
        qx, qy = pts[-1]
        dme = math.hypot(qx - mx, qy - my)
        bd = 1e9
        for e in others:
            d = math.hypot(e["x"] - qx, e["y"] - qy)
            if d < bd:
                bd = d
        if bd > 14.0:
            return False
        return dme > bd + 1.2 and dme > 2.0

    # -------------------------------------------------------------- threats
    def vis_cells(self, bx, by, R):
        W = self.W
        N = self.N
        res = set()
        R2 = (R + 0.7) ** 2
        for ix in range(int(bx - R) - 1, int(bx + R) + 2):
            if ix <= 0 or ix >= N - 1:
                continue
            for iy in range(int(by - R) - 1, int(by + R) + 2):
                if iy <= 0 or iy >= N - 1:
                    continue
                if W[ix * N + iy]:
                    continue
                px = ix + 0.5
                py = iy + 0.5
                if (px - bx) ** 2 + (py - by) ** 2 <= R2 and self.los(bx, by, px, py):
                    res.add(ix * N + iy)
        return res

    def build_threats(self, obs, myid, mx, my, H, alive_pos, others):
        thr = [[] for _ in range(H)]
        NS = 2 * H
        rings = []
        mines = []
        lasers = []
        chase = False
        chase_src = None
        cnt = [0]

        def add(pts, bnc, need_bounce, wgt):
            cnt[0] += 1
            tid = cnt[0]
            L = len(pts)
            for k in range(H):
                j = 2 * k
                if j + 1 >= L:
                    break
                px, py = pts[j + 1]
                r = 2.6 * (k + 1) * DT + 1.0
                if px - mx > r or mx - px > r or py - my > r or my - py > r:
                    continue
                if need_bounce and bnc[j + 1] == 0:
                    if j + 2 < L and bnc[j + 2] > 0:
                        bx, by = pts[j + 2]
                        thr[k].append((px, py, bx, by, wgt, tid))
                    continue
                ax, ay = pts[j]
                thr[k].append((ax, ay, px, py, wgt, tid))
                if j + 2 < L:
                    bx, by = pts[j + 2]
                    thr[k].append((px, py, bx, by, wgt, tid))

        hr = 6.0 * H * DT + 1.5
        hr2 = hr * hr
        sim = self.sim_shell
        for s in obs.get("shells") or ():
            sx = s["x"]
            sy = s["y"]
            dx = sx - mx
            dy = sy - my
            if dx * dx + dy * dy > hr2:
                continue
            bl = s.get("bounces_left", 5)
            if bl is None:
                bl = 5
            own = s.get("owner") == myid
            pts, bnc = sim(sx, sy, s["vx"], s["vy"], bl, NS)
            add(pts, bnc, own and bl >= 5, 1.0)
        for s in obs.get("fragments") or ():
            sx = s["x"]
            sy = s["y"]
            dx = sx - mx
            dy = sy - my
            if dx * dx + dy * dy > 30.0:
                continue
            life = s.get("life_left", 0.6) or 0.0
            n = int(life / SUB) + 1
            if n > NS:
                n = NS
            pts, bnc = sim(sx, sy, s["vx"], s["vy"], 0, n, True)
            add(pts, bnc, False, 1.0)
        for s in obs.get("frags") or ():
            sx = s["x"]
            sy = s["y"]
            fuse = s.get("fuse_left", 1.1) or 0.0
            own = s.get("owner") == myid
            d = math.hypot(sx - mx, sy - my)
            if d > 4.0 * fuse + 9.0:
                continue
            nf = max(1, int(round(fuse / SUB)))
            pts, bnc = sim(sx, sy, s["vx"], s["vy"], 99, min(nf, NS + 20))
            if not own:
                add(pts, bnc, False, 1.0)
            if nf <= NS + 18 and len(pts) >= nf + 1:
                bx, by = pts[nf]
                if math.hypot(bx - mx, by - my) < 4.0 + 2.6 * nf * SUB + 1.0:
                    rings.append((bx, by, nf * SUB, self.vis_cells(bx, by, 4.0)))
        for m in obs.get("missiles") or ():
            x = m["x"]
            y = m["y"]
            tg = m.get("target", -1)
            if tg is None:
                tg = -1
            own = m.get("owner") == myid
            d = math.hypot(x - mx, y - my)
            if tg == myid:
                chase = True
                chase_src = (x, y)
                a = math.atan2(my - y, mx - x)
                pts, bnc = sim(x, y, 4.5 * math.cos(a), 4.5 * math.sin(a), 99, NS)
                add(pts, bnc, False, 2.0)
            elif tg == -1:
                pts, bnc = sim(x, y, m["vx"], m["vy"], 99, 15)
                add(pts, bnc, own, 2.0)
                qx, qy = pts[-1]
                bi = None
                bd = 1e9
                for (i, px, py) in alive_pos:
                    dd = (px - qx) ** 2 + (py - qy) ** 2
                    if dd < bd:
                        bd = dd
                        bi = i
                if bi == myid:
                    chase = True
                    chase_src = (qx, qy)
            else:
                if d < 3.5:
                    pts, bnc = sim(x, y, m["vx"], m["vy"], 99, 10)
                    add(pts, bnc, False, 2.0)
        for q in obs.get("mines") or ():
            qx = q["x"]
            qy = q["y"]
            if (qx - mx) ** 2 + (qy - my) ** 2 < 36.0:
                mines.append((qx, qy))
        for e in others:
            if e.get("weapon") != "laser":
                continue
            ex = e["x"]
            ey = e["y"]
            if math.hypot(ex - mx, ey - my) > 22.0:
                continue
            ta = e.get("turret", 0.0) or 0.0
            for (da, wg) in ((0.0, 1.0), (0.13, 0.45), (-0.13, 0.45)):
                a = ta + da
                x0 = ex + 0.4 * math.cos(a)
                y0 = ey + 0.4 * math.sin(a)
                if self.W[int(x0) * self.N + int(y0)]:
                    continue
                lasers.append((self.beam(x0, y0, a, 30.0, 6), wg))
        return thr, rings, mines, lasers, chase, chase_src

    # ------------------------------------------------------------- planning
    def _run(self, x, y, h, v, w, dang, hits, n1, d, tn, k0, k1, cx):
        thr = cx["thr"]
        mines = cx["mines"]
        lasers = cx["lasers"]
        rings = cx["rings"]
        costs = cx["costs"]
        nc = len(costs)
        kc = cx["kill"]
        H = cx["H"]
        N = self.N
        vt = VF if d > 0 else (-VB if d < 0 else 0.0)
        wt = WMAX * tn
        push = self.push
        cos = math.cos
        sin = math.sin
        for k in range(k0, k1):
            dv = vt - v
            if dv > ACC:
                v1 = v + ACC
            elif dv < -ACC:
                v1 = v - ACC
            else:
                v1 = vt
            dv = vt - v1
            if dv > ACC:
                v2 = v1 + ACC
            elif dv < -ACC:
                v2 = v1 - ACC
            else:
                v2 = vt
            dw = wt - w
            if dw > WACC:
                w1 = w + WACC
            elif dw < -WACC:
                w1 = w - WACC
            else:
                w1 = wt
            dw = wt - w1
            if dw > WACC:
                w2 = w1 + WACC
            elif dw < -WACC:
                w2 = w1 - WACC
            else:
                w2 = wt
            hm = h + (1.5 * w1 + 0.5 * w2) * SUB
            h += (w1 + w2) * SUB
            ds = (v1 + v2) * SUB
            x0 = x
            y0 = y
            x += ds * cos(hm)
            y += ds * sin(hm)
            x, y = push(x, y)
            v = v2
            w = w2
            tf = 1.0 - 0.4 * k / H
            L = thr[k]
            if L:
                pmx = (x0 + x) * 0.5
                pmy = (y0 + y) * 0.5
                rr = 0.46 + 0.006 * k
                rr *= rr
                for (ax, ay, bx, by, wg, tid) in L:
                    if ax - pmx > 0.8 or pmx - ax > 0.8 or ay - pmy > 0.8 or pmy - ay > 0.8:
                        continue
                    if tid in hits:
                        continue
                    if seg_d2(pmx, pmy, ax, ay, bx, by) < rr:
                        hits = hits + (tid,)
                        if wg >= 2.0:
                            dang += kc * tf
                        else:
                            dang += (costs[n1] if n1 < nc else 100.0) * tf * wg
                            n1 += 1
            if mines and (k & 1):
                for (qx, qy) in mines:
                    ddx = x - qx
                    ddy = y - qy
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < 2.6:
                        if d2 < 1.3:
                            dang += 40.0 * tf
                        else:
                            dang += 8.0 * tf
            if lasers and (k == 0 or k == 2 or k == 5):
                for (segs, wg) in lasers:
                    for sg in segs:
                        if seg_d2(x, y, sg[0], sg[1], sg[2], sg[3]) < 0.25:
                            dang += 70.0 * wg * (1.0 - k / 8.0)
                            break
            if rings:
                tk = (k + 1) * DT
                for ri in range(len(rings)):
                    bx, by, tb, vis = rings[ri]
                    if tb <= tk <= tb + 0.65:
                        rid = -1 - ri
                        if rid in hits:
                            continue
                        r = 6.0 * (tk - tb)
                        dd = math.hypot(x - bx, y - by)
                        if dd < 3.95 and abs(dd - r) < 0.6:
                            ci = int(x) * N + int(y)
                            if ci in vis:
                                hits = hits + (rid,)
                                dang += 0.6 * (costs[n1] if n1 < nc else 100.0) * tf
        return (x, y, h, v, w, dang, hits, n1)

    def plan(self, st, cx, navfn, endfn, aim_alpha, aim_w, th, full):
        mx, my, mh, mv, mw = st
        H = cx["H"]
        S = 3
        run = self._run
        pre = []
        for a in ACTS:
            pre.append(run(mx, my, mh, mv, mw, 0.0, (), 0, a[0], a[1], 0, S, cx))
        aimterm = []
        for a in ACTS:
            if aim_w > 0 and aim_alpha is not None:
                wt = WMAX * a[1]
                w1 = approach(mw, wt, WACC)
                w2 = approach(w1, wt, WACC)
                dh = (w1 + w2) * SUB
                e = 9.0
                for c in (-1, 0, 1):
                    ee = abs(wrap(aim_alpha - (th + dh + c * TUR_STEP)))
                    if ee < e:
                        e = ee
                aimterm.append(-aim_w * e)
            else:
                aimterm.append(0.0)
        consts = [None] * 9
        seconds = QUIET2
        if full:
            anyd = False
            for i, a in enumerate(ACTS):
                p = pre[i]
                r = run(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], a[0], a[1], S, H, cx)
                consts[i] = r
                if r[5] > 0:
                    anyd = True
            if anyd:
                seconds = ACTS
        best = -1e18
        bact = ACTS[0]
        for i, a in enumerate(ACTS):
            p = pre[i]
            base = aimterm[i] + (0.06 if a == self.prev_act else 0.0)
            secs = seconds
            if consts[i] is not None and a not in secs:
                secs = secs + (a,)
            for b in secs:
                if b == a and consts[i] is not None:
                    r = consts[i]
                else:
                    r = run(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], b[0], b[1], S, H, cx)
                sc = -r[5] + navfn(r[0], r[1]) + endfn(r[0], r[1], r[3]) + base
                if sc > best:
                    best = sc
                    bact = a
        return bact

    # ----------------------------------------------------------------- goal
    def choose_goal(self, mx, my, hp, shield, weapon, rapid, triple, others, items,
                    scores, myid, t, chase, chase_src):
        fme = self.field(self.cell(mx, my))
        cell = self.cell

        def pdm(x, y):
            v = fme[cell(x, y)]
            return v * 0.5 if v < BIG else 60.0

        mysc = scores[myid] if 0 <= myid < len(scores) else 0
        lead = -1
        lsc = -1e9
        for e in others:
            i = e["id"]
            sc = scores[i] if 0 <= i < len(scores) else 0
            if sc > lsc:
                lsc = sc
                lead = i
        tgt = None
        tbest = 0.0
        des = {}
        for e in others:
            i = e["id"]
            d = pdm(e["x"], e["y"])
            s = 1.0 / (1.0 + d / 7.0)
            ehp = e.get("hp", 2) or 2
            if ehp <= 1:
                s *= 1.5
            if (e.get("shield") or 0) > 0:
                s *= 0.55
            isl = (i == lead and lsc >= mysc and lsc > 0)
            if isl:
                s *= 1.3
            if (t - self.spawn_step.get(i, -100000)) * DT < 2.5 and d < 10:
                s *= 1.3
            if e.get("weapon") == "laser":
                s *= 1.15
            if i == self.target:
                s *= 1.35
            if s > tbest:
                tbest = s
                tgt = e
            des[i] = 1.2 if isl else 1.0
        if tgt is not None:
            self.target = tgt["id"]
            des[tgt["id"]] = des.get(tgt["id"], 1.0) + 0.25
        else:
            self.target = -1

        bi = None
        bis = 0.0
        for it in items:
            typ = it.get("type")
            ix = it.get("x")
            iy = it.get("y")
            if ix is None or iy is None:
                continue
            tl = it.get("time_left", 15.0) or 0.0
            md = pdm(ix, iy)
            if md / 2.3 > tl - 0.2:
                continue
            v = ITEMV.get(typ, 1.0)
            if typ in WEAPON_SET:
                if weapon is not None:
                    v *= 0.5 if ITEMV.get(weapon, 0.0) < ITEMV.get(typ, 0.0) else 0.3
            elif typ == "shield":
                if shield > 4.0:
                    v = 0.4
                elif hp <= 1:
                    v *= 1.5
            elif typ == "rapid" and rapid:
                v *= 0.4
            elif typ == "triple" and triple:
                v *= 0.4
            gi = cell(ix, iy)
            fi = self.field(gi)
            ed = 60.0
            for e in others:
                dv = fi[cell(e["x"], e["y"])]
                if dv < BIG and dv * 0.5 < ed:
                    ed = dv * 0.5
            if ed < md - 0.8:
                v *= 0.3
            elif ed < md + 1.0:
                v *= 0.75
            sc = v / (1.0 + md / 5.0)
            if sc > bis:
                bis = sc
                bi = (gi, ix, iy)

        est = self.est
        if chase:
            near = None
            nd = 1e9
            for e in others:
                d = math.hypot(e["x"] - mx, e["y"] - my)
                if d < nd:
                    nd = d
                    near = e
            if near is not None:
                gx = near["x"]
                gy = near["y"]
                gi = cell(gx, gy)
                f = self.field(gi)
                return (lambda x, y: -est(f, x, y, gi, gx, gy)), tgt, des
            if chase_src is not None:
                sx, sy = chase_src
                return (lambda x, y: 0.6 * math.hypot(x - sx, y - sy)), tgt, des
        if bi is not None and bis >= max(0.3, 0.55 * tbest):
            gi, gx, gy = bi
            f = self.field(gi)
            return (lambda x, y: -est(f, x, y, gi, gx, gy)), tgt, des
        if tgt is not None:
            tx = tgt["x"]
            ty = tgt["y"]
            band = 4.5 if (hp >= 2 or shield > 0) else 5.5
            if weapon == "homing":
                band = 6.0
            dd = math.hypot(tx - mx, ty - my)
            if dd < 8.0 and self.los(mx, my, tx, ty):
                return (lambda x, y: -0.8 * abs(math.hypot(x - tx, y - ty) - band)), tgt, des
            gi = cell(tx, ty)
            f = self.field(gi)
            return (lambda x, y: -est(f, x, y, gi, tx, ty)), tgt, des
        gi = self.center_cell
        f = self.field(gi)
        gx = gi // self.N + 0.5
        gy = gi % self.N + 0.5
        return (lambda x, y: -est(f, x, y, gi, gx, gy)), tgt, des

    # ------------------------------------------------------------------ aim
    def aim(self, mx, my, mh, mv, th, others, weapon, reload_, shells_left, rapid,
            triple, t, tgt, des, myid, held_s, my_mines):
        K = 30
        W = self.W
        N = self.N
        preds = []
        meta = []
        pe = []
        nearest = 1e9
        for e in others:
            ex = e["x"]
            ey = e["y"]
            d = math.hypot(ex - mx, ey - my)
            if d < nearest:
                nearest = d
            if d > 15.0:
                continue
            preds.append((ex, ey, self.predict(e, K)))
            meta.append((int(e.get("hp", 2) or 2), (e.get("shield") or 0) > 0,
                         des.get(e["id"], 1.0)))
            pe.append((d, len(pe), e))
        mode = weapon if weapon in WEAPON_SET else "shell"
        if mode != self.bin_mode:
            self.bins = [(0.0, -1000)] * NBINS
            self.bin_mode = mode
        ready = reload_ <= 1e-6
        if tgt is not None:
            cpx, cpy, vis = self.corner_point(mx, my, tgt["x"], tgt["y"])
            if vis:
                spd = 6.0 if mode == "shell" else (4.0 if mode == "frag" else 4.5)
                default = self.lead_angle(mx, my, tgt, spd)
            else:
                default = math.atan2(cpy - my, cpx - mx)
        else:
            default = th
        fire_n = 0
        alpha = default
        aim_w = 0.15

        if mode == "shell":
            def hits(a):
                return self.shell_hits(mx, my, a, preds, K, mx, my)

            def sval(a):
                r = hits(a)
                if r is None:
                    return -0.3, None
                return self.fan_value((r,), meta), r

            cands = []
            vth = 0.0
            rth = None
            if preds:
                for i in range(8):
                    idx = (self.sweep + i) % NBINS
                    a = idx * BINW
                    v, _ = sval(a)
                    self.bins[idx] = (v, t)
                    cands.append((a, v))
                self.sweep = (self.sweep + 8) % NBINS
                vth, rth = sval(th)
                cands.append((th, vth))
                pe.sort(key=lambda q: q[0])
                for q in pe[:3]:
                    a = self.lead_angle(mx, my, q[2], 6.0)
                    v, _ = sval(a)
                    cands.append((a, v))
                if self.last_alpha is not None:
                    v, _ = sval(self.last_alpha)
                    cands.append((self.last_alpha, v))
                bb = -1
                bv = 0.06
                for idx in range(NBINS):
                    v, tt = self.bins[idx]
                    age = t - tt
                    if age <= 9:
                        v *= (1.0 - 0.06 * age)
                        if v > bv:
                            bv = v
                            bb = idx
                if bb >= 0:
                    a0 = bb * BINW
                    cands.append((a0, bv))
                    for da in (-0.045, 0.045):
                        v, _ = sval(a0 + da)
                        cands.append((a0 + da, v))
            best = None
            bsc = 0.05
            bval = 0.0
            for a, v in cands:
                sc = v - 0.02 * abs(wrap(a - th)) / TUR_STEP
                if sc > bsc:
                    bsc = sc
                    best = a
                    bval = v
            if best is not None:
                alpha = best
                aim_w = 0.35 if bval > 0.2 else 0.15
            if ready and shells_left > 0 and rth is not None:
                rl_div = 3.0 if rapid else 1.0
                opts = []
                if triple:
                    rm = hits(th - FAN)
                    rp = hits(th + FAN)
                    v3 = self.fan_value((rth, rm, rp), meta)
                    opts.append((v3 - 0.18 * 0.5 / rl_div, 1, v3))
                else:
                    opts.append((vth - 0.18 * 0.5 / rl_div, 1, vth))
                    if nearest < 7.0 and shells_left >= 2:
                        ra = hits(th - FAN * 0.5)
                        rb = hits(th + FAN * 0.5)
                        v2 = self.fan_value((ra, rb), meta)
                        opts.append((v2 - 0.18 * 1.125 / rl_div, 2, v2))
                    if nearest < 6.0 and shells_left >= 3:
                        rm = hits(th - FAN)
                        rp = hits(th + FAN)
                        v3 = self.fan_value((rth, rm, rp), meta)
                        opts.append((v3 - 0.18 * 1.75 / rl_div, 3, v3))
                        if nearest < 3.2 and shells_left >= 5:
                            rmm = hits(th - 2 * FAN)
                            rpp = hits(th + 2 * FAN)
                            v5 = self.fan_value((rth, rm, rp, rmm, rpp), meta)
                            opts.append((v5 - 0.18 * 3.0 / rl_div, 5, v5))
                bo = max(opts)
                if bo[2] >= 0.2 and bo[0] > 0.08:
                    fire_n = bo[1]

        elif mode == "laser":
            tl = []
            shmap = {}
            for e in others:
                v = e.get("speed", 0.0) or 0.0
                h = e.get("heading", 0.0) or 0.0
                tl.append((e["id"], e["x"] + v * math.cos(h) * SUB, e["y"] + v * math.sin(h) * SUB))
                shmap[e["id"]] = (e.get("shield") or 0) > 0
            tl.append((myid, mx, my))

            def lval(a):
                c = math.cos(a)
                s = math.sin(a)
                x0 = mx + 0.4 * c
                y0 = my + 0.4 * s
                if W[int(x0) * N + int(y0)]:
                    return -0.5
                f = self.beam_first(self.beam(x0, y0, a), tl, myid)
                if f is None:
                    return 0.0
                if f == myid:
                    return -3.0
                return des.get(f, 1.0) * (0.25 if shmap.get(f) else 1.0)

            cands = []
            vth = lval(th)
            cands.append((th, vth))
            for e in others:
                a = math.atan2(e["y"] - my, e["x"] - mx)
                cands.append((a, lval(a)))
            for i in range(12):
                idx = (self.sweep + i) % NBINS
                a = idx * BINW
                v = lval(a)
                self.bins[idx] = (v, t)
                cands.append((a, v))
            self.sweep = (self.sweep + 12) % NBINS
            bb = -1
            bv = 0.3
            for idx in range(NBINS):
                v, tt = self.bins[idx]
                if t - tt <= 6 and v > bv:
                    bv = v
                    bb = idx
            if bb >= 0:
                a0 = bb * BINW
                for da in (-0.04, -0.02, 0.02, 0.04):
                    cands.append((a0 + da, lval(a0 + da)))
            best = None
            bsc = 0.3
            bval = 0.0
            for a, v in cands:
                sc = v - 0.02 * abs(wrap(a - th)) / TUR_STEP
                if sc > bsc:
                    bsc = sc
                    best = a
                    bval = v
            if best is not None:
                alpha = best
                aim_w = 1.5 if bval >= 0.5 else 0.3
            else:
                aim_w = 0.3
            if ready and vth >= 0.5:
                fire_n = 1

        elif mode == "homing":
            aim_w = 0.3
            if ready and others and self.homing_ok(mx, my, th, others):
                fire_n = 1

        elif mode == "frag":
            aim_w = 0.3
            if ready and preds:
                v = self.frag_val(mx, my, th, preds, meta)
                if v >= 0.45 or (held_s > 10.0 and v >= 0.15):
                    fire_n = 1

        else:  # mine
            aim_w = 0.0
            if ready and mv > 1.0:
                bx = mx - 0.6 * math.cos(mh)
                by = my - 0.6 * math.sin(mh)
                ok = not W[int(bx) * N + int(by)]
                for (qx, qy) in my_mines:
                    if math.hypot(bx - qx, by - qy) < 1.8:
                        ok = False
                if ok and (nearest < 7.0 or held_s > 8.0):
                    fire_n = 1

        self.last_alpha = alpha
        return alpha, aim_w, fire_n

    # ------------------------------------------------------------------ act
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            return {"drive": 0, "turn": 0, "turret": 0, "fire": 0}

    def _act(self, obs):
        idle = {"drive": 0, "turn": 0, "turret": 0, "fire": 0}
        if self.W is None:
            w = obs.get("walls")
            if not w:
                return idle
            self.init_map(w)
        me = obs.get("self") or {}
        t = int(obs.get("t", 0) or 0)
        myid = me.get("id", -1)
        tanks = obs.get("tanks") or []
        self.track(tanks, t)
        if not me.get("alive", True) or (me.get("hp", 1) or 0) <= 0:
            self.prev_h = None
            self.my_w = 0.0
            self.warm()
            return idle

        mx = float(me["x"])
        my = float(me["y"])
        mh = float(me.get("heading", 0.0) or 0.0)
        mv = float(me.get("speed", 0.0) or 0.0)
        th = float(me.get("turret", mh) if me.get("turret") is not None else mh)
        hp = int(me.get("hp", 2) or 0)
        shield = float(me.get("shield", 0) or 0)
        weapon = me.get("weapon")
        reload_ = float(me.get("reload", 0) or 0)
        rapid = float(me.get("rapid", 0) or 0) > 0
        triple = float(me.get("triple", 0) or 0) > 0
        sl = me.get("shells_left")
        shells_left = int(sl) if sl is not None else 10

        if self.prev_h is not None:
            meas = wrap(mh - self.prev_h) / DT
            if abs(meas - self.pred_avg_w) > 1.0:
                self.my_w = max(-WMAX, min(WMAX, meas))
        else:
            self.my_w = 0.0
        mw = self.my_w

        if weapon != self.last_weapon:
            self.last_weapon = weapon
            self.weapon_t0 = t
        held_s = (t - self.weapon_t0) * DT

        others = [e for e in tanks if e.get("alive", True) and e.get("id") != myid]
        scores = obs.get("scores") or []
        H = 16
        alive_pos = [(e["id"], e["x"], e["y"]) for e in others]
        alive_pos.append((myid, mx, my))
        thr, rings, mines, lasers, chase, chase_src = self.build_threats(
            obs, myid, mx, my, H, alive_pos, others)
        anyt = bool(mines or lasers or rings)
        if not anyt:
            for L in thr:
                if L:
                    anyt = True
                    break
        if shield > 0:
            costs = [20.0] + ([45.0, 100.0] if hp >= 2 else [100.0])
            kill = 40.0
        else:
            costs = [45.0, 100.0] if hp >= 2 else [100.0]
            kill = 100.0
        cx = {"thr": thr, "mines": mines, "lasers": lasers, "rings": rings,
              "costs": costs, "kill": kill, "H": H}

        navfn, tgt, des = self.choose_goal(mx, my, hp, shield, weapon, rapid, triple,
                                           others, obs.get("items") or [], scores,
                                           myid, t, chase, chase_src)
        my_mines = [(q["x"], q["y"]) for q in (obs.get("mines") or ()) if q.get("owner") == myid]
        alpha, aim_w, fire_n = self.aim(mx, my, mh, mv, th, others, weapon, reload_,
                                        shells_left, rapid, triple, t, tgt, des, myid,
                                        held_s, my_mines)

        close = []
        aimers = []
        for e in others:
            ex = e["x"]
            ey = e["y"]
            d = math.hypot(ex - mx, ey - my)
            if d < 4.5:
                close.append((ex, ey))
            if d < 7.5 and self.los(ex, ey, mx, my):
                ta = e.get("turret", 0.0) or 0.0
                aimers.append((ex, ey, math.cos(ta), math.sin(ta)))

        def endfn(x, y, v):
            s = 0.12 * abs(v) / VF
            for (ex, ey) in close:
                d = math.hypot(x - ex, y - ey)
                if d < 1.6:
                    s -= 2.0 * (1.6 - d)
            for (ex, ey, c, sn) in aimers:
                rx = x - ex
                ry = y - ey
                pr = rx * c + ry * sn
                if pr > 0:
                    perp = abs(-rx * sn + ry * c)
                    if perp < 0.6:
                        s -= 1.0 * (1.0 - perp / 0.6) + 0.3
            return s

        drive, turn = self.plan((mx, my, mh, mv, mw), cx, navfn, endfn, alpha, aim_w, th, anyt)

        if self.unstick > 0 and not anyt:
            self.unstick -= 1
            drive, turn = self.unstick_act
        else:
            self.unstick = 0
            if drive != 0 and abs(mv) < 0.12:
                self.stuck_n += 1
            else:
                self.stuck_n = 0
            if self.stuck_n > 25:
                self.stuck_n = 0
                self.unstick = 8
                self.unstick_act = (-drive if drive != 0 else -1, self.rng.choice((-1, 1)))

        wt = WMAX * turn
        w1 = approach(mw, wt, WACC)
        w2 = approach(w1, wt, WACC)
        if fire_n > 0:
            dh1 = w1 * SUB
            if abs(dh1) < TUR_SUB * 0.5:
                tcmd = 0
            else:
                tcmd = -1 if dh1 > 0 else 1
        else:
            dh = (w1 + w2) * SUB
            tcmd = 0
            be = 9.0
            for c in (0, 1, -1):
                e = abs(wrap(alpha - (th + dh + c * TUR_STEP)))
                if e < be - 1e-9:
                    be = e
                    tcmd = c

        self.my_w = w2
        self.pred_avg_w = (w1 + w2) * 0.5
        self.prev_h = mh
        self.prev_act = (drive, turn)
        return {"drive": int(drive), "turn": int(turn), "turret": int(tcmd), "fire": int(fire_n)}
```