# PLAN (tank controller)
# 1. Track enemy velocity (lightly smoothed); keep a flat wall grid.
# 2. Movement goal: strafe at ~4.5 m when there is line of sight; otherwise
#    BFS toward the enemy with a line-of-sight-smoothed waypoint. Retreat to the
#    centre BEFORE the safe zone shrinks (3 s lookahead on zone size), keep
#    every goal inside the zone, and shorten strafe range as the zone closes.
# 3. Rehearse 9 constant drive/turn actions for ~1.5 s with approximate tank
#    physics against exact shell physics (bounces included). Own shells count
#    only once bounced. Take the safe action closest to the goal. If every
#    constant action is hit, also try two-phase manoeuvres (switch action after
#    ~0.33 s); otherwise the one that is hit latest. Far threats are pruned.
# 4. Aim with a damped analytic lead, verified by shell simulation. If the
#    direct shot fails, search ricochet angles. Fire a 1-5 shell fan only when
#    a simulated shell hits the predicted enemy AND no shell of the fan can
#    ricochet back near me within its whole lifetime.
import math
import random

DT = 1.0 / 30.0
RAD = 0.35
SHELL_V = 6.0
HOR = 45
MUZZLE = 0.45
TWO_PI = 2.0 * math.pi
FAN = math.radians(6.0)
HIT2 = (RAD + 0.17) ** 2
SELF_SAFE2 = 1.0 ** 2
NEAR = 3.8
SWITCH = 10


def wrap(a):
    return (a + math.pi) % TWO_PI - math.pi


def seg_d2(px, py, x0, y0, x1, y1):
    dx = x1 - x0
    dy = y1 - y0
    ln = dx * dx + dy * dy
    t = ((px - x0) * dx + (py - y0) * dy) / ln if ln > 0 else 0.0
    t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    ex = x0 + t * dx - px
    ey = y0 + t * dy - py
    return ex * ex + ey * ey


class Controller:
    def __init__(self):
        self.W = [1] * 256
        self.rng = random.Random(12345)
        self.prev_enemy = None
        self.ev = (0.0, 0.0)
        self.prev_heading = None
        self.sign = 1
        self.flip = 15
        self.bank = None
        self.bank_t = -99
        self.trail = []
        self.escape = 0
        self.esc_cmd = (-1, 1)

    # ------------------------------------------------------------ main
    def act(self, obs):
        walls = obs.get('walls')
        if walls:
            self.W = [1 if walls[i][j] else 0 for i in range(16) for j in range(16)]
        me = obs['self']
        en = obs['enemy']
        rate = 1.0 / obs['dt']
        if self.prev_enemy is not None:
            rx = (en['x'] - self.prev_enemy[0]) * rate
            ry = (en['y'] - self.prev_enemy[1]) * rate
            vx = 0.4 * self.ev[0] + 0.6 * rx
            vy = 0.4 * self.ev[1] + 0.6 * ry
            sp = math.hypot(vx, vy)
            if sp > 2.2:
                vx *= 2.2 / sp
                vy *= 2.2 / sp
            self.ev = (vx, vy)
        self.prev_enemy = (en['x'], en['y'])
        w = 0.0 if self.prev_heading is None else wrap(me['heading'] - self.prev_heading) * rate
        self.prev_heading = me['heading']

        zl = self.zone_eff(obs)
        threats = self.build_threats(obs['shells'], me['x'], me['y'])
        goal = self.plan(me, en, zl)
        self.update_escape(me, goal)
        drive, turn, dh2 = self.choose_move(me, w, goal, threats, zl)

        angle = self.aim(obs['t'], me, en)
        fire = self.fire_count(me, en)
        turret = 0
        if fire == 0:
            pred = me['turret'] + dh2
            step = 3.0 * 2 * DT
            turret = min((0, -1, 1), key=lambda c: abs(wrap(angle - pred - c * step)))
        return {'drive': drive, 'turn': turn, 'turret': turret, 'fire': fire}

    def zone_eff(self, obs):
        """Zone half-width as it will be about 3 s from now."""
        ahead = 8.0 - 0.02 * (obs['t'] + 45 - 600)
        return max(2.0, min(obs['zone_half'], ahead))

    def update_escape(self, me, goal):
        self.trail.append((me['x'], me['y']))
        if len(self.trail) > 20:
            self.trail.pop(0)
        if self.escape > 0:
            self.escape -= 1
            return
        if len(self.trail) == 20:
            moved = math.hypot(self.trail[-1][0] - self.trail[0][0], self.trail[-1][1] - self.trail[0][1])
            far = math.hypot(goal[0] - me['x'], goal[1] - me['y']) > 1.0
            if moved < 0.25 and far:
                self.escape = 10
                self.esc_cmd = (self.rng.choice((-1, 1)), self.rng.choice((-1, 1)))
                self.trail = []

    # ------------------------------------------------------------ geometry
    def clear(self, x0, y0, x1, y1):
        W = self.W
        dx = x1 - x0
        dy = y1 - y0
        n = max(1, int(math.hypot(dx, dy) / 0.1))
        for i in range(n + 1):
            f = i / n
            if W[int(x0 + dx * f) * 16 + int(y0 + dy * f)]:
                return False
        return True

    def clear_thick(self, x0, y0, x1, y1):
        dx = x1 - x0
        dy = y1 - y0
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return True
        ox = -dy / d * 0.28
        oy = dx / d * 0.28
        return (self.clear(x0, y0, x1, y1) and self.clear(x0 + ox, y0 + oy, x1 + ox, y1 + oy)
                and self.clear(x0 - ox, y0 - oy, x1 - ox, y1 - oy))

    def ray(self, x, y, ang, maxd):
        c = math.cos(ang)
        s = math.sin(ang)
        d = 0.0
        while d < maxd:
            d += 0.1
            if self.W[int(x + c * d) * 16 + int(y + s * d)]:
                return d - 0.1
        return maxd

    # ------------------------------------------------------------ planning
    def plan(self, me, en, zl):
        x, y = me['x'], me['y']
        if zl < 7.9 and max(abs(x - 8.0), abs(y - 8.0)) > zl - 1.2:
            goal = self.waypoint(x, y, 8.0, 8.0)
        else:
            ex, ey = en['x'], en['y']
            d = math.hypot(ex - x, ey - y)
            if d < 9.0 and self.clear(x, y, ex, ey):
                goal = self.strafe_goal(x, y, ex, ey, d, zl)
            else:
                goal = self.waypoint(x, y, ex, ey)
        if zl < 7.9:
            lim = max(1.0, zl - 1.0)
            goal = (min(8.0 + lim, max(8.0 - lim, goal[0])),
                    min(8.0 + lim, max(8.0 - lim, goal[1])))
        return goal

    def strafe_goal(self, x, y, ex, ey, d, zl):
        ang = math.atan2(ey - y, ex - x)
        self.flip -= 1
        if self.flip <= 0:
            if self.rng.random() < 0.5:
                self.sign = -self.sign
            self.flip = self.rng.randint(10, 25)
        free = self.ray(x, y, ang + self.sign * math.pi / 2, 2.5)
        other = self.ray(x, y, ang - self.sign * math.pi / 2, 2.5)
        if free < 1.0 and other > free:
            self.sign = -self.sign
            free = other
        tang = ang + self.sign * math.pi / 2
        move = max(0.5, min(2.0, free - 0.4))
        want = min(4.5, max(2.5, zl * 1.5))
        rad = max(-1.5, min(1.5, (d - want) * 0.6))
        return (x + math.cos(tang) * move + math.cos(ang) * rad,
                y + math.sin(tang) * move + math.sin(ang) * rad)

    def waypoint(self, x, y, tx, ty):
        W = self.W
        start = int(x) * 16 + int(y)
        prev = {start: -1}
        queue = [start]
        for c in queue:
            cx, cy = divmod(c, 16)
            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                n = nx * 16 + ny
                if 0 <= nx < 16 and 0 <= ny < 16 and not W[n] and n not in prev:
                    prev[n] = c
                    queue.append(n)
        end = min(queue, key=lambda c: (c // 16 + 0.5 - tx) ** 2 + (c % 16 + 0.5 - ty) ** 2)
        path = []
        c = end
        while c != -1:
            path.append((c // 16 + 0.5, c % 16 + 0.5))
            c = prev[c]
        path.reverse()
        if len(path) <= 1:
            return (tx, ty)
        for i in range(min(len(path) - 1, 10), 0, -1):
            if self.clear_thick(x, y, path[i][0], path[i][1]):
                return path[i]
        return path[1]

    # ------------------------------------------------------------ rehearsal
    def build_threats(self, shells, mx, my):
        W = self.W
        th = [[] for _ in range(HOR)]
        for s in shells:
            x, y = s['x'], s['y']
            vx = s['vx'] * DT
            vy = s['vy'] * DT
            left = s['bounces_left']
            hot = (not s['own']) or left < 5
            for i in range(HOR):
                nx = x + vx
                ny = y + vy
                if W[int(nx) * 16 + int(ny)]:
                    bx = W[int(nx) * 16 + int(y)]
                    by = W[int(x) * 16 + int(ny)]
                    if bx and not by:
                        vx = -vx
                    elif by and not bx:
                        vy = -vy
                    else:
                        vx = -vx
                        vy = -vy
                    if left == 0:
                        break
                    left -= 1
                    hot = True
                    continue
                if hot and abs(nx - mx) < NEAR and abs(ny - my) < NEAR:
                    th[i].append((x, y, nx, ny))
                x, y = nx, ny
        return th

    def push(self, x, y):
        W = self.W
        for ix in range(int(x - RAD), int(x + RAD) + 1):
            for iy in range(int(y - RAD), int(y + RAD) + 1):
                if W[ix * 16 + iy]:
                    cx = ix if x < ix else (ix + 1 if x > ix + 1 else x)
                    cy = iy if y < iy else (iy + 1 if y > iy + 1 else y)
                    dx = x - cx
                    dy = y - cy
                    d2 = dx * dx + dy * dy
                    if 1e-12 < d2 < RAD * RAD:
                        k = (RAD - math.sqrt(d2)) / math.sqrt(d2)
                        x += dx * k
                        y += dy * k
        return x, y

    def sim_tank(self, state, act, th):
        """act = (drive1, turn1, drive2, turn2, switch_step)."""
        x, y, h, v, w = state
        d1, t1, d2, t2, sw = act
        h0 = h
        dv = 4.0 * DT
        dw = 10.0 * DT
        hd = h
        mind = 99.0
        drive, turn = d1, t1
        for i in range(HOR):
            if i == sw:
                drive, turn = d2, t2
            vt = 2.0 * drive if drive > 0 else 1.0 * drive
            wt = 2.5 * turn
            v += max(-dv, min(dv, vt - v))
            w += max(-dw, min(dw, wt - w))
            h += w * DT
            x += v * math.cos(h) * DT
            y += v * math.sin(h) * DT
            x, y = self.push(x, y)
            if i == 1:
                hd = h
            for x0, y0, x1, y1 in th[i]:
                e2 = seg_d2(x, y, x0, y0, x1, y1)
                if e2 < mind:
                    mind = e2
                if e2 < HIT2:
                    return x, y, h, i, mind, hd - h0
        return x, y, h, -1, mind, hd - h0

    def score_action(self, state, act, th, goal, zl):
        gx, gy = goal
        x, y, h, hit, mind, dh2 = self.sim_tank(state, act, th)
        drive = act[0]
        dist = math.hypot(gx - x, gy - y)
        ref = h if act[2] >= 0 else h + math.pi
        mis = abs(wrap(math.atan2(gy - y, gx - x) - ref))
        cost = dist + 0.5 * mis * min(1.0, dist) + (0.15 if drive < 0 else 0.0)
        close = math.sqrt(mind)
        if close < 1.1:
            cost += 3.0 * (1.1 - close)
        out = max(abs(x - 8.0), abs(y - 8.0)) - (zl - 0.7)
        if out > 0:
            cost += 4.0 * out
        if self.escape > 0 and (act[0], act[1]) == self.esc_cmd:
            cost -= 100.0
        key = (1, -hit, cost) if hit >= 0 else (0, cost, 0.0)
        return key, dh2

    def choose_move(self, me, w, goal, th, zl):
        state = (me['x'], me['y'], me['heading'], me['speed'], w)
        singles = [(d, t) for d in (1, 0, -1) for t in (0, -1, 1)]
        best = None
        for d, t in singles:
            key, dh2 = self.score_action(state, (d, t, d, t, HOR), th, goal, zl)
            if best is None or key < best[0]:
                best = (key, d, t, dh2)
        if best[0][0] == 1:
            for d, t in singles:
                for d2 in (1, -1):
                    for t2 in (0, -1, 1):
                        if (d2, t2) == (d, t):
                            continue
                        key, dh2 = self.score_action(state, (d, t, d2, t2, SWITCH), th, goal, zl)
                        if key < best[0]:
                            best = (key, d, t, dh2)
        return best[1], best[2], best[3]

    # ------------------------------------------------------------ shooting
    def shot(self, sx, sy, ang, ep, steps=45, maxb=2):
        """Returns (min miss distance, bounces, hit_enemy)."""
        W = self.W
        ex, ey, evx, evy = ep
        c = math.cos(ang)
        s = math.sin(ang)
        x = sx + c * MUZZLE
        y = sy + s * MUZZLE
        if W[int(x) * 16 + int(y)]:
            return (9.0, 0, False)
        vx = SHELL_V * c * DT
        vy = SHELL_V * s * DT
        ox = evx * DT
        oy = evy * DT
        b = 0
        best = 81.0
        for _ in range(steps):
            if ox:
                if W[int(ex + ox + (RAD if ox > 0 else -RAD)) * 16 + int(ey)]:
                    ox = 0.0
                else:
                    ex += ox
            if oy:
                if W[int(ex) * 16 + int(ey + oy + (RAD if oy > 0 else -RAD))]:
                    oy = 0.0
                else:
                    ey += oy
            nx = x + vx
            ny = y + vy
            if W[int(nx) * 16 + int(ny)]:
                bx = W[int(nx) * 16 + int(y)]
                by = W[int(x) * 16 + int(ny)]
                if bx and not by:
                    vx = -vx
                elif by and not bx:
                    vy = -vy
                else:
                    vx = -vx
                    vy = -vy
                b += 1
                if b > maxb:
                    break
            else:
                x = nx
                y = ny
            dx = x - ex
            dy = y - ey
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
            if d2 < RAD * RAD:
                return (math.sqrt(d2), b, True)
        return (math.sqrt(best), b, False)

    def self_risk(self, mx, my, ang):
        """True if a shell fired along ang may return near my position after a bounce."""
        W = self.W
        c = math.cos(ang)
        s = math.sin(ang)
        x = mx + c * MUZZLE
        y = my + s * MUZZLE
        if W[int(x) * 16 + int(y)]:
            return True
        vx = SHELL_V * c * DT
        vy = SHELL_V * s * DT
        b = 0
        for _ in range(150):
            nx = x + vx
            ny = y + vy
            if W[int(nx) * 16 + int(ny)]:
                bx = W[int(nx) * 16 + int(y)]
                by = W[int(x) * 16 + int(ny)]
                if bx and not by:
                    vx = -vx
                elif by and not bx:
                    vy = -vy
                else:
                    vx = -vx
                    vy = -vy
                b += 1
                if b > 5:
                    return False
                continue
            x = nx
            y = ny
            if b > 0 and (x - mx) ** 2 + (y - my) ** 2 < SELF_SAFE2:
                return True
        return False

    def lead_angle(self, mx, my, en):
        px = en['x'] - mx
        py = en['y'] - my
        vx, vy = self.ev
        a = vx * vx + vy * vy - SHELL_V ** 2
        b = 2.0 * (px * vx + py * vy)
        c = px * px + py * py
        t = math.sqrt(c) / SHELL_V
        disc = b * b - 4.0 * a * c
        if disc >= 0 and abs(a) > 1e-9:
            sq = math.sqrt(disc)
            pos = [r for r in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)) if r > 0]
            if pos:
                t = min(pos)
        t *= 0.85 if t > 0.9 else 1.0
        return math.atan2(py + vy * t, px + vx * t)

    def enemy_pred(self, en):
        return (en['x'], en['y'], self.ev[0], self.ev[1])

    def aim(self, t, me, en):
        mx, my = me['x'], me['y']
        ep = self.enemy_pred(en)
        lead = self.lead_angle(mx, my, en)
        if self.shot(mx, my, lead, ep)[2]:
            return lead
        if t - self.bank_t >= 4:
            self.bank = self.search_bank(mx, my, ep)
            self.bank_t = t
        if self.bank is not None:
            return self.bank
        return math.atan2(en['y'] - my, en['x'] - mx)

    def search_bank(self, mx, my, ep):
        n = 48
        scored = []
        for k in range(n):
            a = wrap(k * TWO_PI / n)
            scored.append((self.shot(mx, my, a, ep, 40, 2)[0], a))
        scored.sort()
        picks = [scored[0]]
        for s in scored[1:]:
            if abs(wrap(s[1] - picks[0][1])) > 0.3:
                picks.append(s)
                break
        best = None
        for miss, a in picks:
            if miss > 1.2:
                continue
            for off in (0.0, -0.02, 0.02, -0.04, 0.04, -0.06, 0.06):
                r = self.shot(mx, my, a + off, ep, 40, 2)
                if best is None or r[0] < best[0]:
                    best = (r[0], a + off)
        if best is not None and best[0] < 0.33:
            return best[1]
        return None

    def fire_count(self, me, en):
        if me['reload'] > 1e-6 or me['shells_left'] <= 0:
            return 0
        mx, my = me['x'], me['y']
        d = math.hypot(en['x'] - mx, en['y'] - my)
        speed = math.hypot(self.ev[0], self.ev[1])
        if d < 3.3:
            kd = 3
        elif speed < 0.35:
            kd = 2
        elif d > 6.0:
            kd = 5
        else:
            kd = 3
        kd = min(kd, me['shells_left'])
        ep = self.enemy_pred(en)
        risk_cache = {}
        tried = []
        for k in (kd, 3, 2, 1):
            if k > kd or k in tried:
                continue
            tried.append(k)
            angles = [me['turret'] + (j - (k - 1) / 2.0) * FAN for j in range(k)]
            safe = True
            for a in angles:
                key = round(a, 4)
                if key not in risk_cache:
                    risk_cache[key] = self.self_risk(mx, my, a)
                if risk_cache[key]:
                    safe = False
                    break
            if not safe:
                continue
            for a in angles:
                if self.shot(mx, my, a, ep, 45, 3)[2]:
                    return k
        return 0
