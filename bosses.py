"""Bosses while reeling (Helios Sunray, The Olympian Devil and the others): detect attacks the bar has to dodge.

Measured in recordings. All places in units of the reel bar (1036 wide), heights upwards from the middle of the reel
bar."""
import cv2
import numpy as np

from vision import LINE_BGR, STRIP_H, TRACK_W, AnyReader, Keeper, Reel, resize_to, runs

SEE = 0.28                   # this much of the background shines through the empty reel bar


def layers(img):
    """Cut-out of the reel bar -> (above the bar, height of the bar, below the bar) as a colour per column."""
    return [img[a:b].mean(0, dtype=np.float32) for a, b in ((30, 42), (60, 90), (108, 120))]


class BossReader(AnyReader):
    """Reads the bar when it is colourful, see-through or suddenly wider. It is known how the empty reel bar must look in
    front of
        the background: everything else in it is the bar or an attack."""
    own = True
    certain = True
    name = "Boss"
    clock = None             # returns the time, set by the macro

    def reset(self):
        super().reset()
        self.edges = None        # (left, right), last reading
        self.size = None         # width, last reading
        self.speed = 0.0
        self.t = self.real = None
        self.zones = []          # attacks that are on the reel bar right now: no edge there can be trusted
        self.lost_bar = self.lost_tip = 0
        self.blank = 0.0         # how long the line has not been visible
        self.far = [0.0, 0.0]
        self.wrong = 0.0         # how long something elsewhere has been glowing much stronger

    def level(self, img):
        return self

    def fresh(self):
        return self              # finds the bar again by itself

    def begin(self, t, r):
        """Start with what the reader before this one saw safely last."""
        self.line = r.line * TRACK_W
        self.edges, self.size = (r.left * TRACK_W, r.right * TRACK_W), (r.right - r.left) * TRACK_W
        self.t = self.real = t
        return self

    @staticmethod
    def rest(img, spare=None):
        """How much the reel bar differs from what is expected, per column. spare = columns that are not empty."""
        top, mid, low = layers(img)
        want, slack = SEE * (top + low) / 2, SEE / 2 * np.abs(top - low)
        d = mid - want
        free = np.ones(len(d), bool) if spare is None else ~spare
        if free.sum() > 150:                 # if the whole screen flashes, the same colour lies over everything
            d = d - np.median(d[free], 0)
        return np.maximum(np.abs(d) - slack, 0).max(1)

    def read(self, img):
        return self.look(img, self.clock and self.clock())

    def look(self, img, t):
        img = Keeper._shape(img)
        n = TRACK_W
        dt = 1 / 60 if t is None or self.t is None else min(0.3, max(0.0, t - self.t))
        self.t = t
        self.strip = self._frame(img)[0] > 0.5 or self._strip(img)
        x = self._fish(img, dt)
        # reel bar gone, or the line not visible for a long time (slashes cover it for half a second at most): over
        self.blank = 0.0 if not self.lost_tip else self.blank + dt
        if self.edges is None or not self.strip and self.lost_tip or self.blank > 0.9:
            return None
        a, b = (e + self.speed * dt for e in self.edges)
        cols = np.arange(n)
        spare = (cols > a - 40) & (cols < b + 40)
        for u, v in self.zones:
            spare |= (cols > u - 20) & (cols < v + 20)
        d = self.rest(img, spare)
        i = round(min(n - 1, max(0, x)))
        k = slice(max(0, i - 9), min(n, i + 10))
        d[k] = np.linspace(d[max(0, i - 10)], d[min(n - 1, i + 10)], k.stop - k.start)
        d = cv2.blur(d[None], (5, 1), borderType=cv2.BORDER_REPLICATE)[0]
        veil = np.zeros(n, bool)
        for u, v in self.zones:
            veil[max(0, round(u)):max(0, round(v))] = True
        ins = d[(cols > a + 12) & (cols < b - 12) & ~veil]
        body = float(np.median(ins)) if len(ins) > 4 else 60.0
        on = d > max(22.0, 0.42 * min(body, 150))
        gap = 0.0 if self.real is None or t is None else min(0.35, t - self.real)
        reach = 34 + 1500 * max(dt, gap)
        got = [None, None]
        parts = [(p, q) for p, q in runs(on) if q - p >= 14]
        joined = []
        for p, q in parts:                   # slashes cut the bar into pieces
            if joined and p - joined[-1][1] < 10:
                joined[-1] = joined[-1][0], q
            else:
                joined.append((p, q))
        # the bar glows the strongest. If the reading is stuck elsewhere, start again there
        clear = [(float(d[p:q].sum()) if not self._under((p + q) / 2, 0) else 0.0, p, q) for p, q in joined if q - p >= 45]
        most = max(clear, default=(0.0, 0, 0))
        mine = sum(float(d[p:q].sum()) for p, q in joined if min(q, b) - max(p, a) > 0.5 * min(q - p, b - a))
        self.wrong = self.wrong + dt if most[0] > 3 * mine + 1500 else 0.0
        if self.wrong > 0.09 or gap > 0.2 and most[0] > 4000:
            a, b = float(most[1]), float(most[2])
            self.speed, self.wrong, self.size = 0.0, 0.0, b - a
        best = None
        for p, q in joined:                  # the piece that fits the last bar best
            over = min(q, b) - max(p, a)
            miss = abs(p - a) + abs(q - b)
            if q - p >= 28 and over > -reach and (best is None or miss < best[0]):
                best = miss, p, q
        if best:
            _, p, q = best
            for side, (e, old) in enumerate(((p, a), (q, b))):
                if self._under(e, 9):
                    got[side] = self._through(img, old, reach, i)
                elif abs(e - old) < reach:
                    got[side] = float(e)
                    self.far[side] = 0.0
                else:                        # clearly visible, but not where the earlier width points to
                    self.far[side] += dt
                    if self.far[side] > 0.06:
                        got[side], self.far[side] = float(e), 0.0
            wall = [0.0 if p < 3 else None, float(n) if q > n - 3 else None]
            got = [g if g is not None else w for g, w in zip(got, wall)]
        size = self.size or b - a
        if got[0] is None and got[1] is None:
            self.lost_bar += 1
            if self.real is None or t is None or t - self.real > 0.7:
                return Reel(x / n, None, None, False)
            keep = max(0.0, a), min(float(n), b)
            self.edges = keep
            self.speed *= 0.8
            return Reel(x / n, keep[0] / n, keep[1] / n, False)
        if got[0] is None:
            got[0] = max(0.0, got[1] - size)
        elif got[1] is None:
            got[1] = min(float(n), got[0] + size)
        else:
            self.size = got[1] - got[0]
        self.lost_bar = 0
        if dt > 0.004:
            v = (sum(got) - sum(self.edges)) / 2 / dt
            self.speed += min(1.0, dt / 0.03) * (max(-2600, min(2600, v)) - self.speed)
        self.edges, self.real = tuple(got), t
        return Reel(x / n, got[0] / n, got[1] / n, False)

    def _through(self, img, old, reach, fish):
        """The warning of the laser is see-through: the edge of the bar is visible below it as a step in colour."""
        n = TRACK_W
        top, mid, low = layers(img)
        steps = []
        for q in (mid, (top + low) / 2):
            c = np.cumsum(np.concatenate([np.zeros((1, 3), np.float32), np.pad(q, ((15, 15), (0, 0)), mode="edge")]), 0)
            at = np.arange(n) + 15
            steps.append(np.abs((c[at + 14] - c[at + 3] - c[at - 2] + c[at - 13]) / 11).max(1))
        cols = np.arange(n)
        s = steps[0] - 0.4 * steps[1] - 12 * np.abs(cols - old) / reach
        s[(np.abs(cols - old) > reach) | (np.abs(cols - fish) < 24)] = 0
        for u, v in self.zones:                  # at the border of the laser it is its own edge
            s[max(0, round(u) - 16):max(0, round(u) + 17)] = 0
            s[max(0, round(v) - 16):max(0, round(v) + 17)] = 0
        i = int(np.argmax(s))
        return float(i) if s[i] > 22 else None

    def _under(self, x, near):
        """Is there an attack in front of this spot? Then it is not visible whether the bar ends here."""
        return any(u - near < x < v + near for u, v in self.zones)

    def _fish(self, img, dt):
        """The line sticks out above and below the bar. It glides, it does not jump."""
        n = TRACK_W
        old = self.line if self.line is not None else n / 2
        top, low = (img[a:b].astype(np.float32) for a, b in ((36, 46), (104, 114)))
        far = [np.median(np.abs(q - LINE_BGR).max(2), 0) for q in (top, low)]
        hit = [(q < 26).astype(np.float32) for q in far]
        k = [cv2.blur(q[None], (9, 1), borderType=cv2.BORDER_CONSTANT)[0] for q in hit]
        both = np.minimum(*k) + 0.3 * np.maximum(*k)
        pad = np.pad(np.maximum(*k), 16, mode="constant")
        both = both - np.minimum(pad[:-32], pad[32:])            # a wide area in this colour is not the line
        reach = 60 + 1300 * min(0.6, dt + 0.05 * self.lost_tip)
        cols = np.arange(n)
        both = np.where(np.abs(cols - old) < reach, both - 0.25 * np.abs(cols - old) / reach, -1)
        i = int(np.argmax(both))
        if both[i] < 0.45:
            self.lost_tip += 1
            return old
        self.lost_tip = 0
        a, b = max(0, i - 7), min(n, i + 8)
        w = np.maximum(k[0], k[1])[a:b] ** 2
        self.line = float((np.arange(a, b) * w).sum() / max(1e-6, w.sum()))
        return self.line


class Threat:
    """An attack: at the time when, no part of the bar may be between a and b (units of the reel bar)."""

    def __init__(self, name, a, b, when, cost, zone=None):
        self.name, self.a, self.b, self.when, self.cost = name, a, b, when, cost
        self.zone = zone             # (from, to) = how far it visibly covers the reel bar

    @property
    def x(self):
        return (self.a + self.b) / 2


class Attacks:
    """Looks for the warnings. Harp and laser reach high above the reel bar and are unmistakable. Everything else only
    counts after
        the first laser: many things on the reel bars of other rods look just the same."""
    K = 0.125                    # scale used when looking for the harp
    EVERY, CALM = 0.045, 0.08    # how often it looks up, and how often as long as there is no boss yet
    ABOVE, BELOW = 873, 497      # cut-out for the harp
    # height of its upper edge and time since it appeared: first it floats, then it falls
    DROP = (713, 765, 797, 813), (0.67, 0.58, 0.5, 0.38)
    TALL = 16                    # this much more purple; real lasers are at 32 to 48
    STAY = 0.1                   # how long to stay away after the impact
    BLOCKS = {"Spear": 1.57, "Trident": 1.6}

    def __init__(self, w, h, scale, cy):
        self.args = w, h, scale, cy
        x, n = w / 2, (TRACK_W / 2 + 64) * scale
        top = max(0, round(cy - self.ABOVE * scale))
        self.box = max(0, round(x - n)), top, min(w, round(x + n)), max(top + 8, round(cy - self.BELOW * scale))
        self.top = (cy - top) / scale
        self.want = round((TRACK_W + 128) * self.K), max(1, round((self.top - self.BELOW) * self.K))
        from vision import load_asset
        self.form = load_asset("rod_images/boss_harp.png", cv2.IMREAD_GRAYSCALE)[26:40, 4:43].astype(np.float32) / 255 - 0.35
        self.near = []               # what is threatening right now: Threat
        self.past = []               # (time, above, below) of the last frames
        self.tall = []               # (time, purple per column high above the reel bar)
        self.marks = {}              # possible signs on the reel bar
        self.boss = self.devil = False
        self.next = 0.0
        self.found = []              # newly detected

    def add(self, t, new, slack=0.45):
        """New or already known? The same spot at almost the same time is the same attack."""
        for q in self.near:
            if q.name == new.name and abs(q.x - new.x) < 26 and new.when - q.when < slack:
                if q.when - new.when > 0.04:         # comes earlier than expected
                    q.when = new.when
                return
        self.near.append(new)
        self.found.append(new)

    def look(self, t, img, line, grab, cost=0.0, plain=True):
        """img = cut-out of the reel bar, line in units of the reel bar, plain = normal reel bar without its own pattern.
        -> threats"""
        img = Keeper._shape(img)
        top, mid, low = layers(img)
        self._laser(t, top, low, grab)
        if t >= self.next:
            self.next = t + max(self.EVERY if self.boss else self.CALM, 5 * cost)
            a = self._up(t, grab)
            self._harp(t, a)
        if self.devil and plain:
            self._blocks(t, mid, line)
        self.near = [q for q in self.near if t < q.when + 1.0]
        return [q for q in self.near if t < q.when + self.STAY]

    def zones(self, t):
        """What visibly lies over the reel bar right now."""
        return [q.zone for q in self.near if q.zone and (q.when - 1.1 if q.name == "Laser" else q.when - 0.05) < t < q.when + 0.6]

    def _up(self, t, grab):
        a = resize_to(grab(self.box), *self.want).astype(np.int16)
        self.tall = [p for p in self.tall if t - p[0] < 0.4] + [(t, a[..., 0].mean(0) / 2 + a[..., 2].mean(0) / 2 - a[..., 1].mean(0))]
        return a

    # ---- Harp: hangs at the top for about a third of a second, then falls straight down and hits as a beam
    def _harp(self, t, a):
        b, g, r = a[..., 0], a[..., 1], a[..., 2]
        m = ((r > 100) & (r < 225) & (2 * g > r) & (g < 0.75 * r) & (b < 0.42 * r)).astype(np.float32)
        h, w = self.form.shape
        pad = 8
        m = cv2.copyMakeBorder(m, 0, 0, pad, pad, cv2.BORDER_CONSTANT)
        if m.shape[0] < h or m.sum() < 90:
            return
        s = cv2.matchTemplate(m, self.form, cv2.TM_CCORR)
        best = float((np.maximum(self.form, 0) * (self.form > 0)).sum())
        for _ in range(3):
            _, v, _, (x, y) = cv2.minMaxLoc(s)
            if v < 0.6 * best:
                break
            s[max(0, y - 12):y + 13, max(0, x - 20):x + 21] = 0
            part = m[y:y + h, x:x + w]
            if part[self.form < -0.2].mean() > 0.35:         # something must be free between the strings and next to it
                continue
            up = self.top - y / self.K
            if not 690 < up < 845:
                continue
            x = (x + w / 2 - pad) / self.K - 70
            since = float(np.interp(up, *self.DROP)) if up < 806 else 0.0
            self.boss = True
            self.add(t, Threat("Harp", x - 62, x + 62, t + 1.0 - since, 0.22 if not self.devil else 0.07, (x - 62, x + 62)), 1.3)

    # ---- Laser: a column with two sharp edges flashes up, four times, a quarter of a second apart
    def _is_tall(self, t, x, grab):
        """The laser is a column across the whole screen: high above the reel bar it must have become brighter there too.
        """
        old = min((p for p in self.tall if t - p[0] > 0.05), key=lambda p: abs(t - p[0] - 0.12), default=None)
        if old is None:
            return False
        self._up(t, grab)
        d = self.tall.pop()[1] - old[1]
        i, n = (x + 64) * self.K, 78 * self.K
        at = np.arange(len(d)) + 0.5
        inside, outside = np.abs(at - i) < n - 1.5, (np.abs(at - i) > n + 1.5) & (np.abs(at - i) < n + 9)
        return float(np.median(d[inside]) - np.median(d[outside])) > self.TALL

    def _laser(self, t, top, low, grab):
        old = min((p for p in self.past if t - p[0] > 0.045), key=lambda p: abs(t - p[0] - 0.08), default=None)
        self.past = [p for p in self.past if t - p[0] < 0.25] + [(t, top, low)]
        if old is None:
            return
        n, rise = TRACK_W, []
        at = np.arange(n) + 8
        for a, b in ((top, old[1]), (low, old[2])):
            d = np.pad(a - b, ((8, 8), (0, 0)), mode="edge")
            c = np.cumsum(np.concatenate([[0], (d[:, 0] + d[:, 2]) / 2 - d[:, 1]]))
            rise.append((c[at + 8] - c[at + 1] - c[at - 1] + c[at - 8]) / 7)
        best = 0, 0
        for w in (153, 155, 157):
            g = np.minimum(np.minimum(rise[0][:n - w], rise[1][:n - w]), -np.maximum(rise[0][w:], rise[1][w:]))
            j = int(g.argmax())
            best = max(best, (float(g[j]), j + w / 2))
        if best[0] < 26:
            return
        x = best[1]
        if any(q.name == "Laser" and abs(q.x - x) < 26 and t < q.when + 0.3 for q in self.near):
            return                   # the same one flashes again
        if not self._is_tall(t, x, grab):
            return
        self.boss = self.devil = True
        self.add(t, Threat("Laser", x - 80, x + 80, t + 1.0, 0.10, (x - 78, x + 78)), 1.3)

    # ---- Signs on the reel bar
    def _blocks(self, t, mid, line):
        b, g, r = mid.T
        kinds = (("Spear", (r - b > 75) & (r - g > 32), 52, 84, 33), ("Trident", (b - r > 70) & (b - g > 24), 54, 84, 33),
                 ("Sword", (r - b > 55) & (r - g > 55), 3, 10, 0), ("Orb", (b - r > 60) & (b - g > 40), 4, 14, 32),
                 ("Lightning", (r - b > 45) & (g - b > 45) & (np.abs(r - g) < 45), 30, 135, 62))
        for name, on, least, most, half in kinds:
            marks = self.marks.setdefault(name, [])
            for p, q in runs(on):
                if not least <= q - p <= most:
                    continue
                x = (p + q) / 2
                if any(h.a - 30 < x < h.b + 30 and t > h.when - 0.1 for h in self.near):
                    continue                                 # a beam that is just fading
                for m in marks:
                    if abs(m[2] - x) < 5 and t - m[1] < 0.1:
                        m[1], m[2], m[3] = t, x, m[3] + 1
                        break
                else:
                    marks.append([t, t, x, 1, False])
            self.marks[name] = marks = [m for m in marks if t - m[1] < 0.12]
            for m in marks:
                long = {"Sword": 0.1, "Orb": 0.08, "Lightning": 0.12}.get(name, 0.05)
                if name in ("Sword", "Orb") and abs(m[2] - line) < 16:
                    long = 0.55                              # slashes also lie on the fish, but only briefly
                if m[4] or m[3] < 3 or m[1] - m[0] < long:
                    continue
                m[4], x = True, m[2]
                if name in self.BLOCKS:
                    self.add(t, Threat(name, x - half, x + half, m[0] + self.BLOCKS[name], 0.07), 1.3)
                elif name == "Sword":                      # the strike goes to the left or to the right
                    self.add(t, Threat(name, x - 48, x + 48, m[0] + 1.14, 0.075), 1.3)
                elif name == "Orb":
                    self.add(t, Threat(name, x - half, x + half, m[0] + 0.66, 0.07), 1.3)
                else:
                    self.add(t, Threat(name, x - half, x + half, m[0] + 1.17, 0.07), 1.3)


class Planner:
    """Calculates ahead whether the left button should be held: what costs more, being next to the fish for a moment or
    being hit?

        For every position and speed of the bar it works out from back to front what the best way will cost. That way
    it also
        dodges several attacks in a row, and it does not set off if there is not enough time left."""
    STEP = 0.04
    NX, NV = 61, 41
    AWAY = 0.06              # this much progress is lost per second next to the fish
    MARGIN = 0.045           # this much distance to the attack would be good, less is better than nothing

    def __init__(self):
        self.key = self.table = None
        self.at = -9.0

    def _moves(self, accel, half):
        """Where one step leads from every point, held and released."""
        key = round(accel, 1), round(half, 2)
        if key == self.key:
            return
        self.key, d = key, self.STEP
        lo, hi = half, max(half + 0.02, 1 - half)
        self.top = 1.15 * (2 * accel * (hi - lo)) ** 0.5 + 0.3
        self.xs, self.vs = np.linspace(lo, hi, self.NX), np.linspace(-self.top, self.top, self.NV)
        x, v = (q.ravel() for q in np.meshgrid(self.xs, self.vs, indexing="ij"))
        self.moves = []
        for a in (accel, -accel):
            nx, nv = x + v * d + a * d * d / 2, v + a * d
            out = (nx < lo) | (nx > hi)
            self.moves.append(self._mix(np.clip(nx, lo, hi), np.where(out, 0, nv)))

    def _mix(self, x, v):
        """Four neighbours in the grid and their shares."""
        i = np.clip((x - self.xs[0]) / (self.xs[1] - self.xs[0]), 0, self.NX - 1.001)
        j = np.clip((v - self.vs[0]) / (self.vs[1] - self.vs[0]), 0, self.NV - 1.001)
        a, b = i.astype(int), j.astype(int)
        i, j, n = i - a, j - b, self.NV
        return (np.stack([a * n + b, a * n + b + 1, (a + 1) * n + b, (a + 1) * n + b + 1]),
                np.stack([(1 - i) * (1 - j), (1 - i) * j, i * (1 - j), i * j]))

    def hold(self, t, line, x, v, half, accel, threats, goals=(), pad=0.0):
        """t = when a new input takes effect; the bar is then at x with the speed v."""
        if self.table is None or not 0 <= t - self.at < 0.03 or self.seen != len(threats):
            self._solve(t, line, half, accel, threats, goals, pad)
        k = min(len(self.table) - 1, int((t - self.at) / self.STEP) + 1)
        d = self.at + k * self.STEP - t
        cost = []
        for a in (accel, -accel):
            nx, nv = x + v * d + a * d * d / 2, v + a * d
            if not self.xs[0] <= nx <= self.xs[-1]:
                nx, nv = min(self.xs[-1], max(self.xs[0], nx)), 0.0
            at, part = self._mix(np.array([nx]), np.array([nv]))
            cost.append(float((self.table[k][at[:, 0]] * part[:, 0]).sum()))
        return cost[0] < cost[1]

    def _solve(self, t, line, half, accel, threats, goals, pad):
        whole = min(0.49, half + pad)        # for walls and hits the whole bar counts
        self._moves(accel, whole)
        self.at, self.seen = t, len(threats)
        end = max([q.when for q in threats] + [t]) + 0.5
        n = min(56, max(8, int((end - t) / self.STEP) + 1))
        x = self.xs
        off = np.abs(x - line)
        base = (self.AWAY * np.clip((off - half + 0.03) / 0.02, 0, 1) + 0.1 * np.maximum(0, off - half + 0.03) + 0.006 * off / half) * self.STEP
        table = [None] * (n + 1)
        value = np.repeat(base / self.STEP * 0.4, self.NV)
        for k in range(n, -1, -1):
            now, cost = t + k * self.STEP, base
            for q in threats:
                if -0.09 < now - q.when < 0.07:
                    over = np.minimum(x + whole, q.b / TRACK_W) - np.maximum(x - whole, q.a / TRACK_W) + self.MARGIN
                    cost = cost + 0.4 * q.cost * np.clip(over / self.MARGIN, 0, 1) ** 2
            for g in goals:
                if abs(now - g.when) <= self.STEP / 2 or g.stay and now < g.when:
                    cost = cost + (0.03 if g.stay else 0.25 if g.must else 0.04) * np.clip((np.abs(x - g.x) - half + 0.03) / 0.02, 0, 1)
            if k < n:
                value = np.minimum(*((value[at] * part).sum(0) for at, part in self.moves))
            value = value + np.repeat(cost, self.NV)
            table[k] = value
        self.table = table
