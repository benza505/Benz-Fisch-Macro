"""Rods whose reel bar has too much pattern to be read in general. Each has templates from real recordings: a picture of
the bar and one of the fish marker. They are searched in small pieces, so a lot may be in front of them. If the bar
has only one colour and no fixed width (Santa's Wishkeeper), the colour counts: ColorReader.

All sizes in half units (1280 x 720)."""
import cv2
import numpy as np

from bands import BANDS
from vision import STRIP_H, TRACK_W, AnyReader, Reel, load_asset, resize_to, runs

# track: width of the reel bar; mid: middle of the bar template; down: how much is needed below the middle of the reel bar
# edge, parts: the bar is almost empty, so only these pieces count (left, right, top, bottom); edge is the border in the picture
# pole: (top, bottom, left, right) of the pieces of the fish marker, from the middle of the reel bar
PROFILES = {
    "Doomsekkar Rod": {"file": "doomsekkar", "track": 600, "dy": -2,
                       "pole": ((-73, -48, -14, 16), (-47, -24, -14, 12), (-24, 15, -8, 10))},
    "Milk Rod": {"file": "milk", "track": 518, "dy": 0, "mid": 15, "down": 30,
                 "pole": ((-55, -43, -11, 12), (-43, -30, -11, 12), (-30, -17, -11, 12))},
    # guitar with dagger: the edges of the bar left and right, the neck in the middle
    "Blackfairy Rod": {"file": "blackfairy", "track": 518, "dy": 0, "mid": 17, "down": 38, "edge": 12,
                       "parts": ((0, 24, 0, 17), (0, 24, 17, 34), (207, 231, 0, 17), (207, 231, 17, 34),
                                 (87, 110, 0, 17), (87, 110, 12, 34), (120, 143, 0, 17), (120, 143, 12, 34)),
                       "pole": ((-66, -40, -9, 9), (-40, -18, -12, 10), (15, 37, -8, 8))},
    "Santa's Wishkeeper": {"wide": (0.42, 0.56)},           # the bar grows and shrinks in between
    **{name: {"band": reader} for name, reader in BANDS.items()},                     # bands.py
}
# The general readers read these correctly, the white bar looks like any other at the start
NOT_ALONE = {"Luminescent Oath"}
# without their own reader, only for selecting
PLAIN = ["Santa's Miracle Rod", "Nates Blade", "Krampus-Kutter", "Plaguereaver", "Toxinburst Rod", "Wind Elemental", "Antler Rod",
         "Arctic Rod"]
SOUL_ROD = "Blackfairy Rod"
AUTO, OTHER = "Automatic", "Other rod"
CHOICES = [AUTO, *sorted([*PROFILES, *PLAIN]), OTHER]
PAD = 9                  # how much higher or lower the reel bar may be (shakes on hits)
UP, DOWN, SIDE = 73, 15, 40
_seen = {}


def pictures(name):
    if name not in _seen:
        p = PROFILES[name]
        bar, pole = (load_asset("rod_images/%s_%s.png" % (p["file"], q), cv2.IMREAD_COLOR) for q in ("bar", "pole"))
        edge, h, w = p.get("edge", 0), *bar.shape[:2]
        parts = p.get("parts") or [(u, u + 16, 0, h) for u in range(0, w - 15, 16)]
        _seen[name] = ([(a - edge, c, bar[c:d, a:b]) for a, b, c, d in parts], w - 2 * edge,
                       [pole[UP + a:UP + b, SIDE + c:SIDE + d] for a, b, c, d in p["pole"]])
    return _seen[name]


class ProfileReader(AnyReader):
    """Finds the bar and fish marker of a known rod with the templates."""
    own = True               # keeps its own position when something is in front
    PATIENCE = 15            # for this many pictures something may be fully covered
    BOTH = 4                 # and this many for bar and fish marker at the same time

    def __init__(self, w, h, scale, cy, name, middle=False):
        self.name, self.middle = name, middle
        super().__init__(w, h, scale, cy)
        p = PROFILES[name]
        self.track_w = p["track"]
        self.blocks, self.bar_w, self.sticks = pictures(name)
        self.mid, down = p.get("mid", 12), p.get("down", DOWN)
        k = scale * 2                                    # pixels per half unit
        self.want = self.track_w + 2 * SIDE, UP + down + 2 * PAD
        mid = cy + p["dy"] * k
        self.box = (max(0, round(w / 2 - self.want[0] / 2 * k)), max(0, round(mid - (UP + PAD) * k)),
                    min(w, round(w / 2 + self.want[0] / 2 * k)), min(h, round(mid + (down + PAD) * k)))
        self.full_h = round(self.want[1] * k)

    def level(self, img):
        """The same reader, but exactly at the height where the reel bar really is."""
        if self.pos is None:
            return self
        img = resize_to(img, *self.want)
        y0, rows = UP + PAD - self.mid, []
        for u, v, t in self.blocks:
            x = SIDE + round(self.pos) + u
            q = img[y0 + v - PAD:y0 + v + t.shape[0] + PAD, max(0, x - 2):x + t.shape[1] + 2]
            if q.shape[1] >= t.shape[1]:
                r = cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)
                if r.max() > 0.6:
                    rows.append(int(np.argmax(r.max(1))) - PAD)
        w, h, scale, cy = self.args
        off = float(np.median(rows)) * scale * 2 if len(rows) >= 4 else 0.0
        if abs(off) < 1.5:
            return self
        return ProfileReader(w, h, scale, cy + off, self.name, self.middle)

    def shaken(self, on):
        """After a hit in the minigame the picture shakes and smoke covers the fish marker. The fish does not move then."""
        self.PATIENCE, self.BOTH = (120, 15) if on else (ProfileReader.PATIENCE, ProfileReader.BOTH)

    def fresh(self):
        return ProfileReader(*self.args, self.name)

    def reset(self):
        super().reset()
        self.pos = self.tip = None       # left edge of the bar, fish marker
        self.lost_bar = self.lost_tip = 0
        self.score = self.sure = 0.0
        self.certain = False             # was the bar measured with certainty in this picture?

    def read(self, img):
        miss = self.full_h - img.shape[0]
        if miss > 0:
            img = cv2.copyMakeBorder(img, 0, miss, 0, 0, cv2.BORDER_REPLICATE)
        img = resize_to(img, *self.want)
        started = self.pos is not None
        pos, self.score = self._bar(img)
        if self.score < (0.58 if started else 0.74):
            pos = None
        tip, self.sure = self._stick(img) if started or pos is not None else (None, 0.0)
        if self.sure < (0.5 if started else 0.68):
            tip = None
        if not started and (pos is None or tip is None):
            self.strip = False
            return None
        self.certain = pos is not None
        self.lost_bar = 0 if pos is not None else self.lost_bar + 1
        self.lost_tip = 0 if tip is not None else self.lost_tip + 1
        self.pos = self.pos if pos is None else pos
        self.tip = self.tip if tip is None else tip
        self.strip = min(self.lost_bar, self.lost_tip) < self.BOTH and max(self.lost_bar, self.lost_tip) <= 3 * self.PATIENCE
        if not self.strip or self.lost_tip > self.PATIENCE:
            return None
        n = self.track_w
        line = min(1.0, max(0.0, self.tip / n))
        if self.lost_bar > self.PATIENCE:
            return Reel(line, None, None, False)
        left = min(max(0, self.pos), n - self.bar_w)
        return Reel(line, left / n, (left + self.bar_w) / n, False, False, True)

    def _span(self, last, reach, size):
        """Only search where it can be. At the start everything is in the middle."""
        top = self.track_w - size + 12
        if last is None:
            mid = (self.track_w - size) / 2
            return (round(mid - 25), round(mid + 25)) if self.middle else (-12, top)
        return max(-12, round(last - reach)), min(top, round(last + reach))

    def _bar(self, img):
        lost = min(8, self.lost_bar)
        a, b = self._span(self.pos, 45 + 25 * lost, self.bar_w)
        y0 = UP + PAD - self.mid
        n, rows = b - a + 1, []
        for u, v, t in self.blocks:
            x = SIDE + a + u
            q = img[y0 + v - PAD:y0 + v + t.shape[0] + PAD, x - 1:x + n + t.shape[1]]
            r = cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED).max(0)
            rows.append(np.maximum(np.maximum(r[:-2], r[1:-1]), r[2:])[:n])
        s = np.sort(np.clip(np.array(rows), 0, 0.9), 0)
        s = s[round(len(s) * 0.45):].mean(0)               # almost half may be covered
        if self.pos is not None:
            s = s - 0.0006 * np.abs(np.arange(a, b + 1) - self.pos)
        i = int(np.argmax(s))
        flat = np.flatnonzero(s > s[i] - 0.004)            # the maximum is 3 wide: take the middle
        flat = flat[np.abs(flat - i) <= 3]
        return a + float(flat.mean()), float(s[i])

    def _stick(self, img):
        lost = min(8, self.lost_tip)
        a, b = self._span(self.tip, 60 + 30 * lost, 0)
        n, rows = b - a + 1, []
        for t, (u, _, c, _) in zip(self.sticks, PROFILES[self.name]["pole"]):
            x = SIDE + a + c
            y = UP + PAD + u
            q = img[max(0, y - PAD):y + t.shape[0] + PAD, max(0, x):x + n + t.shape[1] - 1]
            r = np.clip(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED).max(0), 0, 0.95)
            rows.append(np.pad(r, (max(0, -x), 0))[:n] if x < 0 else r[:n])
        m = min(map(len, rows))
        s = np.sort(np.array([r[:m] for r in rows]), 0)[1:].mean(0)       # one piece may be covered
        if self.tip is not None:
            s = s - 0.0006 * np.abs(np.arange(a, a + m) - self.tip)
        i = int(np.argmax(s))
        return float(a + i), float(s[i])


class ColorReader(AnyReader):
    """Red bar with round ends whose width changes. Plate, bow and present are on the upper half, so only the lower strip
    of the bar counts."""
    own = True
    PATIENCE = 15

    def __init__(self, w, h, scale, cy, name, middle=False):
        self.name, self.middle = name, middle
        super().__init__(w, h, scale, cy)

    def level(self, img):
        """The same reader, exactly at the height of the bar."""
        w, h, scale, cy = self.args
        img = resize_to(img, TRACK_W, STRIP_H)
        if self.bar is None:
            return self
        a, b = (round(v) for v in self.bar)
        ys = np.flatnonzero(self._red(img[:, a + 40:b - 40]).mean(1) > 0.5)
        off = (ys[-1] - 31 - STRIP_H // 2) * scale if len(ys) else 0.0       # the lower edge is always free
        if abs(off) < 1.5 or abs(off) > 20 * scale:
            return self
        return ColorReader(w, h, scale, cy + off, self.name, self.middle)

    def fresh(self):
        return ColorReader(*self.args, self.name)

    def reset(self):
        super().reset()
        self.bar = self.tip = None
        self.certain = self.whole = False    # whole bar measured, not just one end
        self.lost_bar = self.lost_tip = 0

    @staticmethod
    def _red(img):
        p = img.astype(np.int16)
        g = p[..., :2].max(2)
        return (p[..., 2] > 60) & (p[..., 2] > 1.7 * g + 12)

    def _edges(self, img):
        c = STRIP_H // 2
        part = self._red(img[c + 14:c + 25]).mean(0) > 0.55
        part = cv2.morphologyEx(np.pad(part.astype(np.uint8), 60)[None], cv2.MORPH_CLOSE, np.ones((1, 51), np.uint8))[0][60:-60]
        best = max(runs(part > 0), key=lambda q: q[1] - q[0], default=None)
        if best is None:
            return None
        a, b = max(0, best[0] - 7), min(TRACK_W, best[1] + 7)               # the ends are round
        lo, hi = (v * TRACK_W for v in PROFILES[self.name]["wide"])
        self.whole = bool(lo < b - a < hi)
        if self.whole:
            return a, b
        # One end is covered: the visible one counts
        if self.bar is None or not 0.12 * TRACK_W < b - a < hi:
            return None
        w = self.bar[1] - self.bar[0]
        if abs(a - self.bar[0]) < abs(b - self.bar[1]):
            return a, a + w
        return b - w, b

    def _tip(self, img):
        """Middle of the fish marker. It sticks out at the bottom of the bar and is always free there."""
        line = self._find_line(img)
        if line is not None:
            return line
        c = STRIP_H // 2
        hit = np.abs(img[c - 10:c + 40].astype(np.int16) - (91, 74, 66)).max(2) < 30
        s = cv2.blur((0.5 * hit[:42].mean(0) + 0.5 * hit[42:].mean(0)).astype(np.float32)[None], (9, 1))[0]
        if self.tip is not None:
            s = s - 0.0012 * np.abs(np.arange(TRACK_W) - self.tip)
        i = int(np.argmax(s))
        return float(i) if s[i] > 0.5 else None

    def read(self, img):
        miss = self.full_h - img.shape[0]
        if miss > 0:
            img = cv2.copyMakeBorder(img, 0, miss, 0, 0, cv2.BORDER_REPLICATE)
        img = resize_to(img, TRACK_W, STRIP_H)
        n, started = TRACK_W, self.bar is not None
        bar, tip = self._edges(img), self._tip(img)
        if not started and (bar is None or tip is None or self.middle and
                            max(abs(tip / n - 0.5), abs(sum(bar) / 2 / n - 0.5)) > 0.03):
            self.strip = False
            return None
        self.certain = bool(bar and self.whole)
        self.lost_bar = 0 if bar else self.lost_bar + 1
        self.lost_tip = 0 if tip is not None else self.lost_tip + 1
        self.bar, self.tip = bar or self.bar, self.tip if tip is None else tip
        self.strip = min(self.lost_bar, self.lost_tip) < 4 and max(self.lost_bar, self.lost_tip) <= 3 * self.PATIENCE
        if not self.strip or self.lost_tip > self.PATIENCE:
            return None
        if self.lost_bar > self.PATIENCE:
            return Reel(self.tip / n, None, None, False)
        return Reel(self.tip / n, self.bar[0] / n, self.bar[1] / n, False, False, True)


def own_reader(w, h, scale, cy, name, middle=False):
    p = PROFILES[name]
    if "band" in p and abs(cy - 0.8577 * h) < 30 * scale:
        cy = 0.8577 * h                  # measured while sliding in: in the end the reel bar is always there
    return (p["band"] if "band" in p else ProfileReader if "file" in p else ColorReader)(w, h, scale, cy, name, middle)


class Judgement:
    """Minigame of the Blackfairy Rod ("Soul Judgement"): a knife appears in the middle of the screen and a line runs
    across it. When it is exactly in the middle, the space bar must be pressed. Pressing beside it holds the bar for a
    moment, not pressing at all does no harm."""
    REACH = 110, 330         # the knife can be this far above the bar. Measured: 162, but only in one video
    PADX, PADY = 6, 20       # how far it may be off

    def __init__(self, w, h, scale, cy, above=None):
        """above: height above the bar if it is already known. Otherwise the whole area is searched."""
        img = load_asset("rod_images/blackfairy_knife.png", cv2.IMREAD_UNCHANGED)
        self.knife, self.mask = img[..., :3], img[..., 3] > 200
        self.core = 62, 198, 6, 46                       # left, right, top, bottom: knife everywhere in here
        th, tw = self.mask.shape
        self.want = tw + 2 * self.PADX, th + 2 * self.PADY
        a, b, c, d = self.core
        self.small = cv2.resize(self.knife[c:d, a:b], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        self.rows = np.maximum(self.mask.sum(0), 1)
        self.wide = self.mask.sum(0) >= 12               # only columns that contain enough knife
        self.args = w, h, scale, cy
        self.score = self.looked = 0.0
        self.aim(above)
        self.reset()

    def aim(self, above):
        w, h, scale, cy = self.args
        k, self.above = scale * 2, above
        low, high = (above, above) if above else self.REACH
        self.tall = self.want[1] + round(high - low)
        self.top = high + self.want[1] / 2               # top edge of the area above the bar
        self.box = (max(0, round(w / 2 - self.want[0] / 2 * k)), max(0, round(cy - self.top * k)),
                    min(w, round(w / 2 + self.want[0] / 2 * k)), min(h, round(cy + (self.tall - self.top) * k)))

    def reset(self):
        self.path = []           # (time, line) since the knife is there
        self.done = None         # when it was pressed this time
        self.hit = False         # really pressed, or just too late?
        self.seen = 0.0
        self.speed = 0.0

    def read(self, t, img):
        """True while the knife is visible. Remembers where the line is (0 = middle)."""
        img = resize_to(img, self.want[0], self.tall)
        a, b, c, d = self.core
        y0 = 0
        if self.above is None:                           # height still unknown: rough search first
            r = cv2.matchTemplate(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), self.small, cv2.TM_CCOEFF_NORMED)
            y0 = min(max(0, 2 * cv2.minMaxLoc(r)[3][1] - c - self.PADY), self.tall - self.want[1])
            img = img[y0:y0 + self.want[1]]
        r = cv2.matchTemplate(img[c:d + 2 * self.PADY, a:b + 2 * self.PADX], self.knife[c:d, a:b], cv2.TM_CCOEFF_NORMED)
        _, self.score, _, (x, y) = cv2.minMaxLoc(r)
        if self.score < (0.72 if self.done is None else 0.6):        # after pressing there is a flash in front of it
            return False
        self.seen = t
        h, w = self.mask.shape
        self.found = self.top - y0 - y - h / 2           # this is how far it really is above the bar
        diff = np.abs(img[y:y + h, x:x + w].astype(np.int16) - self.knife).max(2) * self.mask
        s = np.where(self.wide, np.minimum(diff, 90).sum(0) / self.rows, 0).astype(np.float32)
        s = cv2.blur(s[None], (7, 1))[0]
        i = int(np.argmax(s))
        far = np.abs(np.arange(w) - i) > 12
        if s[i] > 14 and s[i] > 2.0 * np.percentile(s[far & self.wide], 90):
            p = np.arange(max(0, i - 5), min(w, i + 6))
            q = np.maximum(s[p] - 0.5 * s[i], 0)
            self.path.append((t, float((p * q).sum() / q.sum()) - w / 2 + x - self.PADX))
        return True

    def due(self):
        """When the line will be in the middle, or None while that is not certain."""
        # only new pictures count, the same one often arrives several times
        p = [b for a, b in zip([(0, None)] + self.path, self.path) if b[1] != a[1] and b[0] > self.path[-1][0] - 0.25]
        if len(p) < 4 or p[-1][0] - p[0][0] < 0.09:
            return None
        t, x = (np.array(v) for v in zip(*p))
        v, x0 = np.polyfit(t - t[-1], x, 1)
        if not 120 < abs(v) < 700 or np.abs(x0 + v * (t - t[-1]) - x).max() > 7 or x0 * v > 0:
            return None                                  # jumps, stands still or has already passed
        self.speed = float(v)
        return t[-1] - x0 / v

    def result(self):
        """Where the line stopped after pressing (0 = middle), "on" if it simply kept moving, otherwise None."""
        x = [b for a, b in self.path if self.done + 0.1 < a < self.done + 0.5]
        if len(x) < 4:
            return None                                  # hit: smoke in front
        if max(x) - min(x) < 5:
            return float(np.median(x))
        return "on" if (x[len(x) // 2] - x[0]) * self.speed > 0 and max(x) - min(x) > 20 else None
