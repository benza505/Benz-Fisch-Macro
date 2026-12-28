"""Minigames of single rods: things the bar should hit besides the fish.

Every game reports the next goals with look(). A goal has a position on the reel bar (0 to 1), a time, and says
whether it matters more than the fish. The controller steers the bar so that both are inside if possible.

Positions in units of the reel bar (1036 wide), measured upwards from its middle."""
from itertools import permutations

import cv2
import numpy as np

from vision import TRACK_W, load_asset, resize_to

NOTES, GIFTS, ARROWS, METEOR = "Pinion's Aria", "Santa's Miracle Rod", "Halibut Harpoon", "Oppressor"
SHAPES = "Noiseform Rod"


class Goal:
    def __init__(self, x, when, must, name, stay=False):
        self.x, self.when, self.must, self.name = x, when, must, name
        self.stay = stay         # True: the bar has to be there all the time from now until when
        self.brake = False       # True: when setting off, allow for the bar possibly still rolling away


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
    """Oppressor: a black ball hangs on a line at the top, the line ends in the frame with the "!" on the reel bar. The
    frame shrinks,
        lights up, and the ball shoots down. When it covers the frame, it is about to hit: exactly then the right
    mouse button has to
        be pressed, and the bar has to be there. About 0.12 s later it is too late. Pressing earlier does nothing.
        Sometimes it bounces off, rises and hits again somewhere else, without a frame and without a "!" (Rebound).
    """
    EVERY = 0.0
    AFTER = 0.15             # how long the bar stays there after the impact. If it leaves earlier, even a
                             # correct click counts as a miss (seen in the game)
    # width of the frame and time until it is too late, from the recordings
    WIDE = 66, 69, 73, 79, 87, 95, 107, 119, 133, 149, 167, 187, 191
    LEFT = 0.15, 0.27, 0.37, 0.47, 0.57, 0.67, 0.77, 0.87, 0.97, 1.07, 1.17, 1.27, 1.45
    COVER = 0.16             # earlier than this it is not the ball that covers the frame
    LAST = 0.11              # press at this time before the end at the latest, even if the ball was not visible
    AGAIN, MOST = 0.06, 3    # more clicks to be safe until the impact, none after the hit
    SHRINK = 80, 185         # in between the width gives the exact time, before that the frame stands still, after that it hardly changes

    def __init__(self, *a):
        super().__init__(*a)
        self.seen, self.spot, self.width, self.bar = -9.0, None, 0, None
        self.clear = None    # the bar when the frame was last clearly visible
        self.back = None     # follows the ball when it bounces off
        self.tone = None     # converts the picture if the colours are changed
        self.stay = None     # (spot, until when the bar has to stay there)
        self.aside = False   # is the mouse pointer already out of the way of the chain?
        self.fresh()

    def fresh(self):
        self.bright, self.clicks, self.ends, self.impact = None, [], [], 0.0
        self.good = []       # times taken from the pictures in which it shrinks evenly
        self.hit = False     # the bar flashed: parried
        self.dim = None      # how bright it was inside the frame while it was still wide

    def look(self, t, grab, reader, cost=0.0):
        """Every picture counts, and the bar stays there until the impact, even when the ball covers everything."""
        self.find(t, grab, reader)
        self.goals = []
        if self.spot is not None:
            if self.back is None and t > self.impact + 0.12:
                self.back = Rebound(self, self.impact)
            self.stay = self.spot, self.impact + self.AFTER
        if self.back is not None:
            self.back.look(t, grab)
            if t > self.back.end:
                self.back = None
            elif self.back.spot is not None and t < self.back.impact + self.AFTER:
                self.stay = self.back.spot, self.back.impact + self.AFTER
        if self.stay is not None and t < self.stay[1]:
            self.goals = [Goal(self.stay[0] / TRACK_W, self.stay[1], True, "Meteor", True)]
        return self.goals

    def find(self, t, grab, reader):
        self.hit = self.hit or bool(self.clicks) and getattr(reader, "flash", False)       # parried
        f, self.tone = getattr(reader, "frame", None), getattr(reader, "tone", None)
        if f is None:
            # Small windows, something white next to it: the frame can be gone for long. A certain one counts until the impact
            if self.spot is not None and t - self.seen > 0.35 and (not self.steady() or t > self.impact + 0.22):
                self.spot = None
                self.fresh()
            return
        x, wide = (f[0] + f[1]) / 2, f[1] - f[0]
        if self.spot is None or abs(x - self.spot) > 14 or wide > self.width + 25:       # a new one
            self.fresh()
            self.back = None
        self.spot, self.width, self.seen = x, wide, t
        # At the end the width hardly changes: average over several pictures
        self.ends = [e for e in self.ends if t - e[0] < 0.3] + [(t, t + float(np.interp(wide, self.WIDE, self.LEFT)))]
        if self.SHRINK[0] < wide < self.SHRINK[1]:
            self.good.append(self.ends[-1])
        self.impact = float(np.median([e[1] for e in (self.good if self.steady() else self.ends)]))
        if wide > 110:
            self.dim = reader.glow
        if wide < 90 and (reader.glow > 138 or self.dim is not None and reader.glow > self.dim + 45):
            self.bright = self.bright or t

    def steady(self):
        """Has it been shrinking evenly for long enough? Hits on the fish look like a frame only for a moment."""
        return (len(self.good) > 4 and self.good[-1][0] - self.good[0][0] > 0.25
                and np.ptp(np.percentile([e[1] for e in self.good], (15, 85))) < 0.12)

    def press(self, t, r):
        """Right-click now?"""
        if r is not None and r.left is not None:
            self.bar = t, r.left, r.right
            if self.spot is not None and self.seen >= t - 0.005:
                self.clear = self.bar
        if self.back is not None:
            return self.back.press(t, self.bar)
        if self.spot is None:
            return False
        left = self.impact - t
        if self.clicks:
            if self.hit or len(self.clicks) >= self.MOST or left < -0.03 or t - self.clicks[-1] < self.AGAIN:
                return False
        else:
            covered = self.bright is not None and 0 < t - self.seen < 0.12 and left < self.COVER
            if left < -0.05 or not covered and left > self.LAST:
                return False
            x = self.spot / TRACK_W
            # the ball often covers an edge of the bar too: then it counts where the bar was just before
            if not any(b and t - b[0] < 0.3 and b[1] - 0.02 <= x <= b[2] + 0.02 for b in (self.bar, self.clear)):
                return False
        self.clicks.append(t)
        return True


class Rebound:
    """The ball after bouncing off: it rises, slows down and falls again. Its path tells where and when it hits."""
    K = 0.125                # how much the picture is scaled down
    FALL = 3220.0            # downward acceleration, from the recording
    LAND = 60.0              # at this height it hits the bar
    SOON, LONG = 0.6, 2.4    # it does not come back earlier or later than this after the first hit
    CLICKS = 0.1, 0.05, 0.0, -0.05             # press this long before the hit, extra clicks do no harm
    NEAR = 22                # this is how well the path has to fit

    def __init__(self, game, since):
        self.box, self.top, self.since, self.tone = game.box, game.top, since, game.tone
        self.want = round((TRACK_W + 2 * game.SIDE) * self.K), round((game.top - game.BELOW) * self.K)
        self.side = game.SIDE
        self.end = since + self.LONG
        self.next, self.turn = 0.0, 0
        self.path = []       # (picture, time, x, height above the reel bar)
        self.spot, self.impact, self.clicks = None, 0.0, 0
        yy, xx = np.mgrid[-15:16, -15:16]
        d = np.hypot(xx, yy)
        self.inside, self.around = ((m / m.sum()).astype(np.float32) for m in (d <= 8.5, (d > 11.5) & (d <= 14.5)))

    def look(self, t, grab):
        if t < self.next or self.clicks:
            return
        self.next, self.turn = t + 0.025, self.turn + 1
        img = resize_to(grab(self.box), *self.want)
        for x, y in self.balls(img if self.tone is None else self.tone(img)):
            up = self.top - y / self.K
            if up > 90:
                self.path.append((self.turn, t, x / self.K - self.side, up))
        self.path = self.path[-90:]
        got = self.course()
        if got and self.since + self.SOON < got[1] < self.end:
            self.spot, self.impact = min(TRACK_W, max(0.0, got[0])), got[1]
            self.end = max(self.end, self.impact + 0.3)

    def balls(self, img):
        """Black discs with a brighter rim, three at most: [(x, y), ...]"""
        g = img.max(2).astype(np.float32)
        a = cv2.filter2D(g, -1, self.inside)
        v, out = np.where(a < 40, cv2.filter2D(g, -1, self.around) - a, 0), []
        for _ in range(3):
            _, m, _, (x, y) = cv2.minMaxLoc(v)
            if m < 6:
                break
            out.append((x + 0.5, y + 0.5))
            v[max(0, y - 10):y + 11, max(0, x - 10):x + 11] = 0
        return out

    def course(self):
        """The path that fits most of the spots: (x, time) of the hit."""
        if len(self.path) < 5:
            return None
        n, t, x, h = np.array(self.path).T
        t0 = t[-1]
        t = t - t0
        flat, best, keep = h + self.FALL / 2 * t * t, 4, None       # without gravity the path is straight
        for j in range(len(t) - 1, max(-1, len(t) - 10), -1):
            for i in range(j):
                d = t[j] - t[i]
                if not 0.08 < d < 0.8 or abs(x[j] - x[i]) > 700 * d:
                    continue
                ok = ((abs(flat[i] + (flat[j] - flat[i]) / d * (t - t[i]) - flat) < self.NEAR)
                      & (abs(x[i] + (x[j] - x[i]) / d * (t - t[i]) - x) < self.NEAR))
                if ok.sum() > best and np.ptp(h[ok]) > 80:          # what does not move is not a ball
                    best, keep = ok.sum(), ok
        if keep is None or len(set(n[keep])) < 5:
            return None
        t, x, h, flat = t[keep], x[keep], h[keep], flat[keep]
        g = self.FALL
        v, c = np.polyfit(t, flat, 1)
        if np.ptp(t) > 0.5 and len(t) > 9:                          # seen for long enough: measure the acceleration itself
            a, v2, c2 = np.polyfit(t, h, 2)
            if 0.8 < -2 * a / g < 1.25:
                g, v, c = -2 * a, v2, c2
        root = v * v + 2 * g * (c - self.LAND)
        if root < 0:
            return None
        s = (v + root ** 0.5) / g
        return float(np.polyval(np.polyfit(t, x, 1), s)), float(t0 + s)

    def press(self, t, bar):
        if self.spot is None or self.clicks >= len(self.CLICKS) or t < self.impact - self.CLICKS[self.clicks]:
            return False
        x = self.spot / TRACK_W
        if t > self.impact + 0.1 or bar is None or t - bar[0] > 0.3 or not bar[1] - 0.02 <= x <= bar[2] + 0.02:
            return False
        self.clicks += 1
        return True


class Shapes(Game):
    """Noiseform Rod: a shape (square, circle or triangle) flashes three times in the middle of the screen. After that
    all three lie
        on the reel bar, and about 2.1 s later beams strike there. The bar then has to be on the shape from before:
    that gives
        20 % progress, a wrong one means no control for a moment.
        The yellow arrows that fall in between always land on the fish. For those the bar only has to stay with it.
    """
    EVERY = 0.04
    WAIT = 2.1               # from the fields to the beams
    NAMES = "Square", "Circle", "Triangle"
    SIZE = 64                # the picture of the middle is made this small, the shape is then 32 wide
    forms = {}

    def __init__(self, w, h, scale, cy):
        super().__init__(w, h, scale, cy)
        # the shape is in the middle of the screen, a little lower because of the Roblox bar at the top. It is 375 units wide
        n, y = 375 * scale, 0.53 * h
        self.mid = max(0, round(w / 2 - n)), max(0, round(y - n)), min(w, round(w / 2 + n)), min(h, round(y + n))
        self.note, self.past, self.flash_t, self.clear_t = None, None, -9.0, -9.0
        self.votes = [0.0] * 3
        self.start = None        # since when the fields have been there
        self.spots = []          # [position, how often seen, score for each shape, since when]

    @classmethod
    def shape(cls, i, size):
        """Outline of a shape, white on black."""
        if (i, size) not in cls.forms:
            z = 8 * size
            p = np.zeros((round(z * 1.25),) * 2, np.uint8)
            c, r = p.shape[0] / 2, z / 2
            if i == 0:
                cv2.rectangle(p, (round(c - r), round(c - r)), (round(c + r), round(c + r)), 255, -1)
            elif i == 1:
                cv2.circle(p, (round(c), round(c)), round(r), 255, -1)
            else:
                cv2.fillConvexPoly(p, np.int32([(c, c - r), (c + 1.04 * r, c + 0.96 * r), (c - 1.04 * r, c + 0.96 * r)]), 255)
            cls.forms[i, size] = cv2.resize(p, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
        return cls.forms[i, size]

    def look(self, t, grab, reader, cost=0.0):
        super().look(t, grab, reader, cost)
        if self.start is not None:
            x = self.choice(t)
            impact = self.start + self.WAIT
            if t > impact + 0.2:
                self.note = {"what": "Shape", "form": self.NAMES[int(np.argmax(self.votes))], "spot": x}
                self.start, self.spots, self.votes, self.goals, self.clear_t = None, [], [0.0] * 3, [], t
            elif x is not None:
                # leave the fish only as late as necessary, then stay there until after the impact
                late = t > impact - 0.8
                self.goals = [Goal(x / TRACK_W, impact + (0.12 if late else -0.6), True, "Shape", late)]
                self.goals[0].brake = True
        return self.goals

    def find(self, t, grab, reader):
        if self.start is None:
            self.flash(t, grab)
        if t - self.flash_t < 1.5 or self.start is not None:
            self.fields(t, reader)

    def flash(self, t, grab):
        """What changed from one look to the next looks exactly like the shape when it flashes."""
        img = resize_to(grab(self.mid), self.SIZE, self.SIZE).astype(np.int16)
        past, self.past = self.past, (t, img)
        if past is None or past[1].shape != img.shape or t - past[0] > 0.4:
            return
        d = np.clip(np.abs(img - past[1]).sum(2), 0, 90).astype(np.uint8)
        if d.mean() < 8 or d.min(0).max() > 60:          # nothing new, or the whole picture is different
            return
        got = []
        for i in range(3):
            got.append(max(cv2.matchTemplate(d, self.shape(i, s), cv2.TM_CCOEFF_NORMED)[2:-2, 2:-2].max() for s in (28, 32, 36)))
        best = int(np.argmax(got))
        if got[best] < 0.62 or got[best] < sorted(got)[1] + 0.05:
            return
        if t - self.flash_t > 1.5:
            self.votes = [0.0] * 3
        self.flash_t = t
        for i in range(3):
            self.votes[i] += float(got[i])

    def fields(self, t, reader):
        """The white symbols on the reel bar. Count over several frames: fish and arrow sometimes cover them."""
        img = getattr(reader, "seen", None)
        if img is None:
            return
        white = np.clip(img[56:94].min(2), 0, 255).astype(np.uint8)
        got = np.stack([cv2.matchTemplate(white, self.shape(i, 25), cv2.TM_CCOEFF_NORMED).max(0) for i in range(3)])
        off, top, hits = self.shape(0, 25).shape[1] / 2, got.max(0), 0
        for _ in range(3):
            i = int(np.argmax(top))
            if top[i] < 0.68:
                break
            top[max(0, i - 60):i + 61] = 0
            x, hits = i + off, hits + 1
            p = next((q for q in self.spots if abs(q[0] - x) < 9), None)
            if p is None:
                self.spots.append([x, 1, got[:, i].copy(), t])
            else:
                p[0] += (x - p[0]) / min(p[1] + 1, 10)
                p[1] += 1
                p[2] += got[:, i]
        if self.start is None and hits > 1:
            self.start = t

    def choice(self, t):
        """Position of the shape that flashed before."""
        want = int(np.argmax(self.votes))
        spots = [q for q in self.spots if q[1] > 2]
        if self.votes[want] <= 0 or not spots:
            return None
        # the three fields appear at the same moment. Whatever came at another time is something bright in the background
        group = max(([q for q in spots if abs(q[3] - p[3]) < 0.13] for p in spots), key=lambda g: (min(3, len(g)), sum(q[1] for q in g)))
        group = sorted(group, key=lambda q: -q[1])[:3]
        if len(group) > 1:
            self.start = min(q[3] for q in group)
        if len(group) == 3:
            best = max(permutations(range(3)), key=lambda p: sum(q[2][i] / q[1] for q, i in zip(group, p)))
            return group[best.index(want)][0]
        if t - self.start < 0.5:
            return None
        # one of them was covered at first
        fits = [q for q in (group if len(group) > 1 else []) + spots if int(np.argmax(q[2])) == want]
        return fits[0][0] if fits else None


GAMES = {NOTES: Notes, GIFTS: Gifts, ARROWS: Arrows, METEOR: Meteor, SHAPES: Shapes}
