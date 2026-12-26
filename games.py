"""Minigames of single rods: things the bar should hit besides the fish.

Every game reports the next goals with look(). A goal has a position on the reel bar (0 to 1), a time, and says
whether it matters more than the fish. The controller steers the bar so that both are inside if possible.

Positions in units of the reel bar (1036 wide), measured upwards from its middle."""
import cv2
import numpy as np

from vision import TRACK_W, load_asset, resize_to

NOTES, GIFTS, ARROWS, METEOR = "Pinion's Aria", "Santa's Miracle Rod", "Halibut Harpoon", "Oppressor"


class Goal:
    def __init__(self, x, when, must, name):
        self.x, self.when, self.must, self.name = x, when, must, name


class Game:
    EVERY = 0.05             # how often to look, seconds
    ABOVE, BELOW, SIDE = 1181, 40, 30          # area above the reel bar

    def __init__(self, w, h, scale, cy):
        self.args = w, h, scale, cy
        x, n = w / 2, (TRACK_W / 2 + self.SIDE) * scale
        top = max(0, round(cy - self.ABOVE * scale))
        self.box = max(0, round(x - n)), top, min(w, round(x + n)), max(top + 8, min(h, round(cy - self.BELOW * scale)))
        self.top = (cy - top) / scale          # how far the upper edge is above the middle of the reel bar
        self.next = 0.0
        self.goals = []

    def look(self, t, grab, reader, cost=0.0):
        """Look for new goals. Less often on slow PCs, reading the reel bar comes first."""
        if t >= self.next:
            self.next = t + max(self.EVERY, 5 * cost)
            self.find(t, grab, reader)
        self.goals = [g for g in self.goals if g.when > t - 0.05]
        return self.goals


class Falling(Game):
    """Something falls straight down from above. Several pictures tell where and when it arrives. Only what falls like in
    the recordings counts, everything else in the picture is ignored."""
    SMALL = 0.25             # how much the picture is scaled down
    V0, A, START = 460.0, 450.0, 1133.0        # speed and acceleration at this height
    LAND = 60.0              # at this height it touches the bar
    HITS, SPAN, DENSE = 3, 0.09, 0.6           # how often and how long it must be visible
    TOL = 12
    MUST, NAME = True, ""

    def __init__(self, *a):
        super().__init__(*a)
        self.want = round((TRACK_W + 2 * self.SIDE) * self.SMALL), round((self.top - self.BELOW) * self.SMALL)
        self.tracks, self.looks = [], []
        self.pace = 1.0      # 1 = as fast as in the recordings

    def clock(self, up):
        """Time since START when it is this high above the reel bar."""
        d = np.maximum(self.START - np.asarray(up, float), -200)
        return (np.sqrt(np.maximum(self.V0 ** 2 + 2 * self.A * d, 0)) - self.V0) / self.A

    def spots(self, img):
        """Spots in the scaled picture: [(x, y), ...]"""
        raise NotImplementedError

    def find(self, t, grab, reader):
        img = resize_to(grab(self.box), *self.want)
        self.looks = [q for q in self.looks if t - q < 2] + [t]
        used = set()
        for x, y in self.spots(img):
            x, up = x / self.SMALL - self.SIDE, self.top - y / self.SMALL
            c, best = float(self.clock(up)), None
            for q in self.tracks:
                t0, x0, c0 = q[-1]
                if id(q) in used or t0 >= t or abs(x - x0) > self.TOL:
                    continue
                pace = (t - t0) / max(1e-6, c - c0) if c > c0 else 9
                slack = 0.02 / max(0.02, t - t0)           # a short distance says little about the speed
                if 0.7 - slack < pace < 1.35 + 2 * slack and (best is None or len(q) > len(best)):
                    best = q
            if best is None:
                self.tracks.append([(t, x, c)])
                used.add(id(self.tracks[-1]))
            else:
                best.append((t, x, c))
                used.add(id(best))
        self.tracks = [q for q in self.tracks if t - q[-1][0] < 0.22][-60:]
        new = []
        for q in self.tracks:
            goal = self.arrival(q)
            if goal is not None:
                new.append(goal)
        old = [g for g in self.goals if not any(abs(g.x - n.x) < 0.04 and abs(g.when - n.when) < 0.35 for n in new)]
        self.goals = sorted(old + new, key=lambda g: g.when)

    def arrival(self, q):
        span = q[-1][0] - q[0][0]
        if len(q) < self.HITS or span < self.SPAN or len(q) < self.DENSE * sum(q[0][0] <= s <= q[-1][0] for s in self.looks):
            return None
        t, x, c = (np.array(v) for v in zip(*q))
        end = float(self.clock(self.LAND))
        pace, at = np.polyfit(c - end, t - t[-1], 1)
        if np.abs(pace * (c - end) + at - (t - t[-1])).max() > 0.045 or not 0.7 < pace < 1.35:
            return None
        if span < 0.3:                       # not visible long enough yet: use the speed of the last ones
            w = span / 0.3
            pace = w * pace + (1 - w) * self.pace
            at = float(np.mean(t - t[-1] - pace * (c - end)))
        else:
            self.pace = float(pace)
        return Goal(float(np.median(x)) / TRACK_W, float(t[-1] + at), self.MUST, self.NAME)


class Notes(Falling):
    """Pinion's Aria: every note caught is worth a lot, every missed one makes the bar smaller. They come first."""
    NAME = "Note"

    def __init__(self, *a):
        super().__init__(*a)
        self.forms = []
        for i in (1, 2):
            p = load_asset("rod_images/pinion_note%d.png" % i, cv2.IMREAD_COLOR)
            p = cv2.resize(p, None, fx=self.SMALL, fy=self.SMALL, interpolation=cv2.INTER_AREA)
            self.forms.append(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY))

    def spots(self, img):
        img, out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), []
        for p in self.forms:
            h, w = p.shape
            if img.shape[0] < h or img.shape[1] < w:
                return []
            r = cv2.matchTemplate(img, p, cv2.TM_CCOEFF_NORMED)
            for _ in range(4):
                _, v, _, (x, y) = cv2.minMaxLoc(r)
                if v < 0.66:
                    break
                out.append((v, x + w / 2, y + h / 2))
                r[max(0, y - 9):y + 10, max(0, x - 9):x + 10] = 0
        best = []
        for v, x, y in sorted(out, reverse=True):          # the single note is also part of the double one
            if all(abs(x - a) > 9 or abs(y - b) > 9 for a, b in best):
                best.append((x, y))
        return best


class Gifts(Falling):
    """Santa's Miracle Rod: presents in many colours spin while falling. Looks for anything that moves."""
    NAME, MUST = "Present", False
    SMALL = 0.125
    V0, A, START = 690.0, 285.0, 1177.0
    HITS, SPAN, DENSE, TOL = 7, 0.32, 0.75, 26

    def __init__(self, *a):
        super().__init__(*a)
        self.past = []       # (time, picture)

    def spots(self, img):
        t = self.looks[-1]
        img = img.astype(np.int16)
        self.past = [p for p in self.past if t - p[0] < 0.4 and p[1].shape == img.shape]
        old = [min(self.past, key=lambda p: abs(t - p[0] - w), default=None) for w in (0.13, 0.27)]
        self.past.append((t, img))
        if None in old or old[0] is old[1] or t - old[0][0] < 0.09:
            return []
        # different from before and from the time before that: only what is there now, not the spot where it was
        d = np.minimum(np.abs(img - old[0][1]).sum(2), np.abs(img - old[1][1]).sum(2)).astype(np.float32)
        d, out = cv2.blur(np.minimum(d, 150), (9, 9)), []
        for _ in range(12):
            _, v, _, (x, y) = cv2.minMaxLoc(d)
            if v < 38:
                break
            out.append((x + 0.5, y + 0.5))
            d[max(0, y - 9):y + 10, max(0, x - 9):x + 10] = 0
        return out


class Arrows(Game):
    """Halibut Harpoon: a blue "!" appears above the reel bar, arrows are about to fall there. They only count if both
    the fish and the spot are inside the bar."""
    ABOVE, BELOW = 106, 44
    AFTER = 0.9              # how long the arrows fall after the "!" is gone

    def find(self, t, grab, reader):
        k = 0.5
        img = resize_to(grab(self.box), round((TRACK_W + 2 * self.SIDE) * k), round((self.ABOVE - self.BELOW) * k)).astype(np.int16)
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        blue = ((b > 105) & (b > 1.7 * g) & (b > 1.9 * r)).astype(np.float32)
        s = cv2.boxFilter(blue, -1, (23, 23))[blue.shape[0] // 2]
        i = int(np.argmax(s))
        around = [s[j] for j in (i - 30, i + 30) if 0 <= j < len(s)]
        if s[i] > 0.55 and max(around, default=0) < 0.25:
            self.goals = [Goal(min(1.0, max(0.0, (i / k - self.SIDE) / TRACK_W)), t + self.AFTER, False, "Arrows")]


class Meteor(Game):
    """Oppressor: a black ball hangs from a line at the top, which ends in the frame with the "!" on the reel bar. The
    frame shrinks, lights up, and the ball shoots down. Once it covers the frame it is about to hit: exactly then the
    right mouse button must be pressed, and the bar must be there. About 0.12 s later it is too late. Earlier does
    nothing."""
    EVERY = 0.0
    EARLY = 0.2              # how long before the end the bar should be there
    # width of the frame and time until it is too late, from the recordings
    WIDE = 66, 69, 73, 79, 87, 95, 107, 119, 133, 149, 167, 187, 191
    LEFT = 0.15, 0.27, 0.37, 0.47, 0.57, 0.67, 0.77, 0.87, 0.97, 1.07, 1.17, 1.27, 1.45
    COVER = 0.18             # earlier than this it is not the ball that covers the frame
    LAST = 0.085             # press at this time before the end at the latest, even if the ball was not visible
    AGAIN = 0.055            # second click to be safe, extra ones do no harm

    def __init__(self, *a):
        super().__init__(*a)
        self.seen, self.spot, self.width, self.bar = -9.0, None, 0, None
        self.note = None     # what happened last, for the log
        self.fresh()

    def fresh(self):
        self.bright, self.clicks, self.ends, self.impact = None, [], [], 0.0

    def look(self, t, grab, reader, cost=0.0):
        """Every picture counts, and the bar stays there until the impact, even when the ball covers everything."""
        self.find(t, grab, reader)
        self.goals = []
        if self.spot is not None and t < self.impact:
            self.goals = [Goal(self.spot / TRACK_W, max(t + 0.01, self.impact - self.EARLY), True, "Meteor")]
        return self.goals

    def find(self, t, grab, reader):
        f = getattr(reader, "frame", None)
        if f is None:
            if self.spot is not None and t - self.seen > 0.35:
                self.note = {"impact": "over", "pressed": bool(self.clicks)}
                self.spot = None
                self.fresh()
            return
        x, wide = (f[0] + f[1]) / 2, f[1] - f[0]
        if self.spot is None or abs(x - self.spot) > 14 or wide > self.width + 25:       # a new one
            self.fresh()
        self.spot, self.width, self.seen = x, wide, t
        # At the end the width hardly changes: average over several pictures
        self.ends = [e for e in self.ends if t - e[0] < 0.3] + [(t, t + float(np.interp(wide, self.WIDE, self.LEFT)))]
        self.impact = float(np.median([e[1] for e in self.ends]))
        if wide < 90 and reader.glow > 138:
            self.bright = self.bright or t

    def press(self, t, r):
        """Right-click now?"""
        if self.spot is None:
            return False
        if r is not None and r.left is not None:
            self.bar = t, r.left, r.right
        left = self.impact - t
        if self.clicks:
            if len(self.clicks) > 1 or t - self.clicks[0] < self.AGAIN:
                return False
        else:
            covered = self.bright is not None and self.seen < t and left < self.COVER
            if left < -0.05 or not covered and left > self.LAST:
                return False
            x = self.spot / TRACK_W
            if self.bar is None or t - self.bar[0] > 0.3 or not self.bar[1] - 0.02 <= x <= self.bar[2] + 0.02:
                return False
        self.clicks.append(t)
        return True


GAMES = {NOTES: Notes, GIFTS: Gifts, ARROWS: Arrows, METEOR: Meteor}
