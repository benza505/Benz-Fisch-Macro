"""Controller for reeling: decides in every frame whether the left button should be down.

Holding accelerates the bar to the right, releasing to the left.
Units: width of the reel bar = 1, time in seconds."""
from collections import deque


def slope(samples):
    """Slope of a fitted line through [(t, x), ...]."""
    n = len(samples)
    if n < 2:
        return 0.0
    mt = sum(t for t, _ in samples) / n
    mx = sum(x for _, x in samples) / n
    d = sum((t - mt) ** 2 for t, _ in samples)
    return sum((t - mt) * (x - mx) for t, x in samples) / d if d > 1e-9 else 0.0


class Controller:
    BRAKE = 0.65    # share of the acceleration that is planned for braking
    HEDGE = 0.45    # offset towards the middle, share of half the bar width
    WIN = 1.6       # time window for the speed, in game frames
    LAG = 1.0       # extra delay per game frame at low FPS
    FOLLOW = 0.5    # follow the fish's speed only half: it often turns around suddenly

    def __init__(self, latency=0.045, accel=1.1):
        self.latency = latency
        self.accel = accel         # learned while reeling
        self.reset()

    def reset(self):
        self.bar = deque(maxlen=12)
        self.line = deque(maxlen=12)
        self.cmd = deque(maxlen=40)     # (t, held)
        self.hold = False
        self.last_learn = 0.0
        self.seen = None                # last measured values
        self.seen_t = 0.0
        self.frame = 1 / 60             # estimated time between game frames
        self.goals = []                 # what the bar should hit besides the fish (games.Goal)
        self.threats = []               # what it should dodge (bosses.Threat)
        self.pad = 0.0                  # the bar is really this much wider on each side than it is read
        self.planner = None             # bosses.Planner, only while something is threatening

    def update(self, t, line, left, right):
        """left/right may be None (bar not readable in this frame)."""
        # If the game runs at low FPS, the same picture arrives several times. That is
        # not a new measurement, otherwise the speed would look like 0.
        now = (line, left, right)
        same = self.seen is not None and left is not None and self.seen[1] is not None \
            and max(abs(a - b) for a, b in zip(now, self.seen)) < 0.0004
        if same and t - self.seen_t < 0.09:
            return self._decide(t, *now)
        if self.seen is not None and not same and t - self.seen_t < 0.12:
            self.frame += 0.15 * (t - self.seen_t - self.frame)
        self.seen, self.seen_t = now, t

        if self.line and abs(line - self.line[-1][1]) > 0.12:
            self.line.clear()           # the fish has jumped: the old speed is worthless
        self.line.append((t, line))
        if left is None:
            if not self.bar or t - self.bar[-1][0] > 0.25:
                must = next((g for g in self.goals if g.must and g.stay and g.when > t), None)
                if must is not None and self.bar:
                    return self._set(t, must.x > self.bar[-1][1])       # roughly towards where it has to be now
                return self._set(t, line > 0.5)
            half = self.half
        else:
            half = self.half = (right - left) / 2
            self.bar.append((t, (left + right) / 2))
            self._learn(t, half)
        return self._decide(t, line, left, right)

    def _decide(self, t, line, left, right):
        half = self.half
        # At low FPS the speed needs a longer time window
        ref, wide = self.seen_t, self.WIN * self.frame
        vb = slope([p for p in self.bar if ref - p[0] < max(0.055, wide)])
        vl = slope([p for p in self.line if ref - p[0] < max(0.075, wide)])
        line += max(-2.5, min(2.5, vl)) * (t - ref)
        # Keys and clicks only take effect in the next game frame
        latency = self.latency + self.LAG * max(0.0, self.frame - 1 / 60)
        vl = max(-2.5, min(2.5, vl))

        # Include inputs that were already sent but are not visible yet
        tb, x = self.bar[-1]
        now = tb
        end = t + latency
        while now < end:
            dt = min(0.005, end - now)
            v_in = self._cmd_at(now - latency)
            x += vb * dt
            vb += (self.accel if v_in else -self.accel) * dt
            now += dt

        if self.threats and self.planner is not None and half < 0.49:
            return self._set(t, self.planner.hold(end, line + 0.1 * vl, x, vb, half, self.accel, self.threats, self.goals, self.pad))

        # Look further ahead when the fish is fast; at the edge the middle of
        # the bar cannot get closer to the wall than half its width.
        target = line + vl * (latency + 0.03)
        # The fish only has to be inside the bar: stay a little towards the middle,
        # then the way is shorter when it jumps next.
        off = self.HEDGE * half
        target += max(-off, min(off, 0.5 - target))
        lo, hi = half + 0.004, 1 - half - 0.004
        goal = self._goal(t, line, x, half, latency, vb) if self.goals else None
        if goal is not None:
            near = max(goal[0], min(goal[1], target))
            if near != target:
                target, vl = near, 0.0
        if lo < hi:
            if target < lo or target > hi:
                vl = 0.0
            target = max(lo, min(hi, target))
        else:
            target, vl = 0.5, 0.0

        e = target - x
        # Highest speed from which braking in time is still possible
        v = min((2 * self.BRAKE * self.accel * abs(e)) ** 0.5, 9 * abs(e))
        want = self.FOLLOW * vl + (v if e > 0 else -v)
        return self._set(t, vb < want)

    def _goal(self, t, line, x, half, latency, vb):
        """Where the middle of the bar may be so that the next goal is inside as well: (from, to), otherwise None."""
        for g in self.goals:
            if g.when < t:
                continue
            room = max(0.3 * half, half - (0.06 if g.stay else 0.035 if g.must else 0.02))
            a, b = max(g.x, line) - room, min(g.x, line) + room
            if a <= b:
                return a, b                 # both fit
            if not g.must:
                continue                    # the fish comes first
            if g.stay:
                return g.x - room, g.x + room   # go there at once and stay there
            way = max(0.0, abs(g.x - x) - room)
            need = 2 * (way / max(0.3, self.accel)) ** 0.5 + latency + 0.12
            if g.brake and way:             # if it is still rolling the other way, it has to stop first
                a, away = max(0.3, 0.85 * self.accel), max(0.0, -vb if g.x > x else vb)
                need = away / a + 2 * ((way + away * away / (2 * a)) / a) ** 0.5 + latency + 0.2
            if g.when - t < need:
                return g.x - room, g.x + room
            return None                     # still time for the fish
        return None

    def _set(self, t, hold):
        self.hold = hold
        self.cmd.append((t, hold))
        return hold

    def _cmd_at(self, t):
        for ct, h in reversed(self.cmd):
            if ct <= t:
                return h
        return False

    def _learn(self, t, half):
        """Acceleration of the current rod, from phases with the same input."""
        w = [p for p in self.bar if t - p[0] < 0.15]
        if len(w) < 7 or t - self.last_learn < 0.05 or w[-1][0] - w[0][0] < 0.09:
            return
        if any(p[1] - half < 0.02 or p[1] + half > 0.98 for p in w):
            return
        a, b = w[0][0] - self.latency - 0.02, t - self.latency + 0.01
        used = [h for ct, h in self.cmd if a <= ct <= b]
        if len(used) < 4 or len(set(used)) != 1:
            return
        m = len(w) // 2
        dt = (w[-1][0] + w[m][0] - w[m - 1][0] - w[0][0]) / 2
        acc = (slope(w[m:]) - slope(w[:m])) / dt
        acc = acc if used[0] else -acc
        if 0.25 < acc < 8:
            self.accel += 0.2 * (acc - self.accel)
            self.last_learn = t
