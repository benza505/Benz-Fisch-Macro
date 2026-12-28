"""Readers for rods with their own reel bar, where the bar is recognised by colour and structure (not by a fixed
picture).

All sizes in units of the reel bar: area 1036 x 150, the middle of the reel bar is in row 75."""
import time

import cv2
import numpy as np

from vision import STRIP_H, TRACK_W, AnyReader, Reel, load_asset, resize_to, runs


def share(hit, close, thin=0):
    """Columns in which more than half of the rows match; small gaps closed, thin pieces removed."""
    m = (hit.mean(0) > 0.55).astype(np.uint8)
    pad = close + 5
    m = np.pad(m, pad)[None]
    if thin:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, thin), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, close), np.uint8))
    return runs(m[0][pad:-pad] > 0)


def peak(score, last, least):
    """Best position for the fish. On a tie the one closest to the last wins."""
    s = cv2.blur(score.astype(np.float32)[None], (7, 1))[0]
    if last is not None:
        s = s - 0.0005 * np.abs(np.arange(len(s)) - last)
    i = int(np.argmax(s))
    if s[i] < least:
        return None
    near = np.arange(max(0, i - 7), min(len(s), i + 8))
    w = np.maximum(s[near] - 0.6 * s[i], 0)
    return float((near * w).sum() / w.sum())


def beside(a, k):
    """Smaller and larger value k columns to the left and right. Outside, the edge counts."""
    n = a.shape[-1]
    i = np.arange(n)
    left, right = a[..., np.maximum(i - k, 0)], a[..., np.minimum(i + k, n - 1)]
    return np.minimum(left, right), np.maximum(left, right)


class BandReader(AnyReader):
    """Common part: keep bar and fish when something covers them for a moment. What bar and fish are is defined by the
    classes below with _bar and _tip."""
    own = True
    sharp = False            # the line is clearly recognised by its shape, then it may also be outside the bar
    STALE = 0.2              # how long the last measurement stays valid when something is in front, seconds
    NO_BAR, NO_TIP = 0.35, 1.5     # after that the reel bar is gone
    SETTLE = 0.5             # how long the reel bar slides in at the start, its height is not measured before
    WIDE = 0.15, 0.8         # width of the bar, share of the reel bar
    STEADY = 0.12            # how much the width may change from picture to picture

    def __init__(self, w, h, scale, cy, name, middle=False):
        self.name, self.middle = name, middle
        super().__init__(w, h, scale, cy)

    EDGES = 48, 102          # upper and lower edge of the bar in the area

    LOOK = ()                # colours from top to bottom in the middle of the bar, rows 60 to 92

    def like(self, img, bar, tip):
        """Does the bar really look like the one of this rod? Only asked when the rod is not selected."""
        x = np.arange(max(0, round(bar[0]) + 14), min(TRACK_W, round(bar[1]) - 14), 3)
        x = x[np.abs(x - tip) > 30]
        if len(x) < 10:
            return False
        p, want = np.median(img[:, x], 1), np.array(self.LOOK)
        rows = np.arange(60, 93, 4)
        return min(np.abs(p[rows + far] - want).mean() for far in range(-12, 31, 2)) < 20       # it slides in from below

    def level(self, img):
        """The same reader, but exactly at the height of the bar: at the start the reel bar slides in from below."""
        if self.bar is None or self.lost_bar:
            return self
        img = resize_to(img, TRACK_W, STRIP_H).astype(np.int16)
        x = np.arange(max(0, round(self.bar[0]) + 14), min(TRACK_W, round(self.bar[1]) - 14), 3)
        x = x[np.abs(x - self.tip) > 30]
        if len(x) < 10:
            return self
        p = np.median(img[:, x], 1)
        step = np.abs(p[4:] - p[:-4]).sum(1)                  # step[i]: jump around row i + 2
        far = np.arange(-24, 25)
        got = sum(np.minimum(step[e - 2 + far], 160) for e in self.EDGES)
        i = int(np.argmax(got))
        near = got[max(0, i - 3):i + 4] > 0.9 * got[i]
        off = float(np.mean(far[max(0, i - 3):i + 4][near]))
        w, h, scale, cy = self.args
        if abs(off) < 1.5 or got[i] < 90 or got[i] < 1.35 * got[24]:
            return self
        return type(self)(w, h, scale, cy + off * scale, self.name, self.middle)

    def fresh(self):
        return type(self)(*self.args, self.name)

    def reset(self):
        super().reset()
        self.bar = self.tip = None
        self.certain = False
        self.lost_bar = self.lost_tip = self.odd = 0
        self.bar_t = self.tip_t = self.born = 0.0        # last seen, first seen

    def _settle(self, new):
        """If only one end is visible, it counts together with the known width."""
        lo, hi = (v * TRACK_W for v in self.WIDE)
        if new is None or not 0.5 * lo < new[1] - new[0] < hi:
            return None
        a, b = new
        if self.bar is None:
            return new if b - a > lo else None
        w = self.bar[1] - self.bar[0]
        if abs(b - a - w) <= max(12, self.STEADY * w):
            self.odd = 0
            return new
        self.odd += 1
        if self.odd > 8 and b - a > lo:      # the width really is a different one
            self.odd = 0
            return new
        if min(abs(a - self.bar[0]), abs(b - self.bar[1])) > 90:
            return None
        return (a, a + w) if abs(a - self.bar[0]) < abs(b - self.bar[1]) else (b - w, b)

    def read(self, img):
        miss = self.full_h - img.shape[0]
        if miss > 0:
            img = cv2.copyMakeBorder(img, 0, miss, 0, 0, cv2.BORDER_REPLICATE)
        img = resize_to(img, TRACK_W, STRIP_H).astype(np.int16)
        n, started, t = TRACK_W, self.bar is not None, time.perf_counter()
        self.tipped = started and self._tip(img)
        bar = self._bar(img)
        self.certain = bar is not None
        bar = self._settle(bar)
        tip = self.tipped if started else self._tip(img) if bar is not None else None
        # While sliding in, the fish may first be detected wrongly: then it may still appear anywhere
        far = 60 + 60 * self.lost_tip if t - self.born < 1.5 else min(300, 60 + 60 * self.lost_tip)
        if started and tip is not None and abs(tip - self.tip) > far:
            tip = None                       # no fish is that fast
        if not started and (bar is None or tip is None or not bar[0] - 20 < tip < bar[1] + 20 and not self.sharp or self.middle and
                            (max(abs(tip / n - 0.5), abs(sum(bar) / 2 / n - 0.5)) > 0.03 or not self.like(img, bar, tip))):
            self.bar = None
            self.strip = False
            return None
        if not started:
            self.born = t
        self.lost_bar = 0 if bar else self.lost_bar + 1
        self.lost_tip = 0 if tip is not None else self.lost_tip + 1
        self.bar, self.tip = bar or self.bar, self.tip if tip is None else tip
        self.bar_t, self.tip_t = t if bar else self.bar_t, t if tip is not None else self.tip_t
        no_bar, no_tip = t - self.bar_t, t - self.tip_t
        # Some floors are as grey as the fish marker: without a bar the reeling is over
        self.strip = min(no_bar, no_tip) < 0.1 and no_bar < (2.5 if self.sharp else self.NO_BAR) and no_tip < self.NO_TIP
        if self.strip and self.sharp and no_bar > self.STALE:
            return Reel(self.tip / n, None, None, False, False, True)        # the reeling is still going on, only the bar is covered
        if not self.strip or max(no_bar, no_tip) > self.STALE:
            return None
        return Reel(self.tip / n, max(0, self.bar[0]) / n, min(n, self.bar[1]) / n, False, False, True)

    @staticmethod
    def _longest(parts):
        return max(parts, key=lambda q: q[1] - q[0], default=None)

    def _slate(self, img, color=(91, 74, 66), far=26):
        """The usual grey fish marker: it sticks out of the bar at the top and bottom."""
        hit = np.abs(img[32:115] - np.array(color)).max(2) < far
        s = 0.35 * hit[:14].mean(0) + 0.35 * hit[72:].mean(0) + 0.3 * hit[26:63].mean(0)
        return peak(s - 0.5 * beside(s, 16)[0], self.tip, 0.4)

class Onirifalx(BandReader):
    """Light blue bar with a gradient to the right, black fish marker with a light edge."""
    LOOK = [(240, 214, 173)] * 9
    EDGES = 42, 106
    WIDE = 0.25, 0.8

    def _bar(self, img):
        p = img[56:97:4]
        return self._longest(share((p[..., 0] > 150) & (p[..., 0] - p[..., 2] > 56) & (p[..., 1] > p[..., 2] + 5), 45, 9))

    def _tip(self, img):
        g = img.max(2)
        out = np.concatenate([g[33:41], g[108:114]])
        side = beside(out, 10)[0]
        return peak(((out < 32) & (side > out + 22)).mean(0), self.tip, 0.4)


class Halibut(BandReader):
    """Purple reel bar in a golden frame. The bar is only a little lighter, the fish marker is a black arrow."""
    LOOK = [(148, 68, 81), (155, 72, 81), (157, 71, 81), (157, 74, 84), (164, 78, 88),
            (157, 70, 83), (157, 71, 83), (154, 68, 81), (64, 38, 52)]
    EDGES = 52, 96
    WIDE = 0.2, 0.75

    def _bar(self, img):
        p = np.concatenate([img[62:68], img[83:88]])
        hit = (p[..., 2] > 60) & (p[..., 0] - p[..., 2] > 35) & (p[..., 0] - p[..., 1] > 50)
        q = self._longest(share(hit, 45, 9))
        return q and (q[0] - 4, q[1] + 4)            # the ends have a dark border

    def _tip(self, img):
        g = img.max(2)
        return peak(((g[46:54] < 45).mean(0) + (g[98:105] < 45).mean(0) + (g[62:88] < 45).mean(0)) / 3, self.tip, 0.55)


class Pinion(BandReader):
    """Light reel bar, the bar has a glowing edge and changes colour. The fish marker is turquoise at the top, purple at
    the bottom."""
    LOOK = [(253, 195, 185)] * 9
    EDGES = 45, 105
    WIDE = 0.06, 0.8
    STEADY = 0.25            # missed notes make the bar smaller at once

    def _bar(self, img):
        g = img.max(2)
        rim = np.minimum(g[44:48].max(0), g[101:105].max(0)) > 143
        return self._longest(share(rim[None], 41, 15))

    def _tip(self, img):
        a, b = img[33:42], img[107:113]
        top = (a[..., 0] > 190) & (a[..., 1] > 170) & (a[..., 2] < 150)
        low = (b[..., 0] > 190) & (b[..., 1] < 185) & (b[..., 2] > 150)
        return peak(0.5 * top.mean(0) + 0.5 * low.mean(0), self.tip, 0.4)


class Tone:
    """Converts changed colours back to the usual ones: first less colourful, then each colour on its own."""
    def __init__(self, much, table, strong):
        self.much, self.table = much, table
        self.strong = strong     # so different that it is better even if the bar was already detected
        k = (1 - 1 / much) / 3
        self.mix = np.full((3, 3), k, np.float32) + np.eye(3, dtype=np.float32) / much

    def __call__(self, img):
        return cv2.LUT(cv2.transform(img, self.mix) if self.much > 1 else img, self.table)


PAIR = "pair"              # search for the frame while its centre is not known yet


class Oppressor(BandReader):
    """Black reel bar with a grid, grey cylinder as bar, silver spear as fish marker. After an impact everything is red.
    """
    NO_BAR = 0.7             # during an impact everything is covered for a moment
    LOOK = [(108, 92, 77), (125, 108, 93), (142, 125, 110), (149, 133, 116), (142, 127, 110),
            (129, 113, 98), (110, 95, 83), (85, 74, 65), (65, 58, 51)]
    EDGES = 48, 48           # at the bottom the cylinder fades into black
    WIDE = 0.2, 0.75
    spear = None

    def reset(self):
        super().reset()
        self.sharp = self.flash = False
        self.frame, self.glow = None, 0.0        # frame around the "!": left, right; how brightly it glows inside
        self.near = None         # frame: centre, time, width and how often in a row it was there
        self.maybe = []          # (centre, width) of possible frames next to something white
        self.lift, self.sure = 0, 0              # how many rows lower than usual it is, and how often it was there
        self.widths, self.framed = [], -9.0      # width of the bar when nothing was in front of it; when the frame was last there
        self.tone = None         # converts changed colours back

    def read(self, img):
        if self.bar is not None or self.tone is not None:
            return super().read(img if self.tone is None else self.tone(img))
        got = super().read(img)
        tone = self._toned(img)
        if tone is None or got is not None and not tone.strong:
            return got
        self.reset()                         # changed colours: once more with the converted ones
        got = super().read(tone(img))
        if got is not None and self.like(tone(resize_to(img, TRACK_W, STRIP_H)).astype(np.int16), self.bar, self.tip):
            self.tone = tone
            return got
        self.reset()
        return super().read(img)

    def _toned(self, img):
        """Colour programs, HDR and other screens make everything brighter, darker, paler, more colourful or yellowish.
        The structure of
                the bar stays: if a simple conversion brings it to the usual colours, that conversion counts
        everywhere."""
        img = resize_to(img, TRACK_W, STRIP_H)
        p = np.median(img[48:124, np.r_[418:484:6, 552:618:6]], 1)             # at the start the bar is in the middle
        want = np.array(self.LOOK, float)
        tint, mean = want - want.mean(1, keepdims=True), want.mean(0)
        slope = (want - mean) / ((want - mean) ** 2).sum(0)       # best-fit line, for all heights at once
        q = p[12 + np.arange(-12, 31, 2)[:, None] + np.arange(0, 33, 4)]
        gray = q.mean(2, keepdims=True)
        rise = np.maximum(0.3, (gray * slope).sum((1, 2)) / 3)
        much = ((q - gray) * tint).sum((1, 2)) / (tint * tint).sum() / rise
        much = np.where((much > 1.5) & (much < 5), much, 1.0)     # this much more colourful than usual
        q = gray + (q - gray) / much[:, None, None]
        g = (q * slope).sum(1)
        o = q.mean(1) - g * mean
        off = (np.abs(want * g[:, None] + o[:, None] - q).mean(1) / np.maximum(g, 0.1)).max(1)
        i = int(np.argmin(off))
        off, much, fit = off[i], float(much[i]), list(zip(g[i].tolist(), o[i].tolist()))
        if off > 9 or not all(0.45 < g < 1.8 and -90 < o < 60 for g, o in fit):
            return None
        table = np.zeros((1, 256, 3), np.uint8)
        for c, (g, o) in enumerate(fit):
            black = min(float(np.percentile(img[57:67, :, c], 3)), o + 40 * g)
            white = max(o + g * 150 + 1, min(255, o + g * 255))
            table[0, :, c] = np.interp(np.arange(256), (black, o + g * 60, o + g * 150, white), (0, 60, 150, 255))
        return Tone(much, table, much > 1 or not all(0.8 < v < 1.25 for v, _ in fit))

    def level(self, img):
        new = super().level(img if self.tone is None else self.tone(img))
        new.tone = self.tone
        return new

    def fresh(self):
        new = super().fresh()
        new.tone = self.tone
        return new

    def _settle(self, new):
        """Frame, ball and the spear next to it look like a piece of the bar or cover its edge. As long as one of them
                is there, the earlier width counts and the edge that moved less."""
        t = time.perf_counter()
        if self.frame is not None:
            self.framed = t
        free = self.tipped is None or not new or new[0] + 30 < self.tipped < new[1] - 30
        if t - self.framed > 0.35:
            new = super()._settle(new)
            if new and free:
                self.widths = self.widths[-30:] + [new[1] - new[0]]
            return new
        if not new or self.bar is None or len(self.widths) < 10:
            return super()._settle(new)
        w, (a, b) = float(np.median(self.widths)), new
        if abs(b - a - w) > 8:
            left, right = abs(a - self.bar[0]), abs(b - self.bar[1])
            if min(left, right) > 90:
                return None
            a, b = (a, a + w) if left < right else (b - w, b)
        self.odd = 0
        return a, b

    def _frame(self, img):
        """The white frame that is about to be hit. Only its corners are white. Depending on the resolution and the
        ground behind
                the bar, its height is measured a little differently, so the frame is also searched for above and
        below."""
        t, white, pale = time.perf_counter(), img.min(2) > 195, self._pale(img)
        f = self._find(img, white) or self._find(img, pale)
        if f is None and self.near and self.near[3] > 3 and t - self.near[1] < 0.5:           # something else next to it is white: only search around its centre
            f = self._find(img, white, self.near) or self._find(img, pale, self.near)
        if f is None:
            f = self._guess(self._find(img, white, PAIR) or self._find(img, pale, PAIR))
        if f:
            x, wide, old = sum(f) / 2, f[1] - f[0], self.near
            same = old and t - old[1] < 0.5 and abs(x - old[0]) < 9 and wide < old[2] + 6
            self.near = x, t, wide, old[3] + 1 if same else 1
        return f

    @staticmethod
    def _pale(img):
        """White that a colour program, HDR or another screen has made darker or yellowish."""
        most = img.max(2)
        return (most > 165) & (img.min(2) > 0.6 * most)

    def _guess(self, f):
        """Two corners of the same width next to something white: they only count after standing around the same centre
        for several pictures."""
        if f is None:
            self.maybe = []
            return None
        x, wide = sum(f) / 2, f[1] - f[0]
        if self.maybe and (abs(x - self.maybe[-1][0]) > 5 or wide > self.maybe[-1][1] + 6):
            self.maybe = []
        self.maybe = self.maybe[-5:] + [(x, wide)]
        return f if len(self.maybe) > 4 else None

    def _find(self, img, w, near=None):
        many = w.sum(1) > 15
        for d in sorted(range(-24, 25, 2), key=lambda d: abs(d - self.lift)):
            if self.sure > 7 and abs(d - self.lift) > 2:
                break                        # the height is settled, anything white elsewhere is not a frame
            if many[41 + d:47 + d].any() and many[103 + d:109 + d].any():
                f = self._corners(img, w, d, near)
                if f:
                    self.lift, self.sure = d, self.sure + 1 if abs(d - self.lift) < 3 else 1
                    return f
        return None

    def _corners(self, img, w, d, near=None):
        both = np.minimum(w[41 + d:47 + d].max(0), w[103 + d:109 + d].max(0))
        x = np.flatnonzero(both)
        if near is None:
            return self._corner(img, w, d, x, int(x[0]), int(x[-1])) if len(x) > 15 else None
        parts = [p for p in runs(both) if p[1] - p[0] > 3]
        if near is PAIR:
            for (a, c), (e, b) in zip(parts, parts[1:]):
                if 12 < c - a < 42 and abs(b - e - c + a) < 5 and b - a > 90:
                    f = self._corner(img, w, d, x[(x >= a) & (x < b)], a, b - 1)
                    if f:
                        return f
            return None
        for a, _ in parts:
            for _, b in parts:
                if abs(a + b - 1 - 2 * near[0]) < 9 and b - a < near[2] + 6:         # it only gets narrower
                    f = self._corner(img, w, d, x[(x >= a) & (x < b)], a, b - 1)
                    if f:
                        return f
        return None

    def _corner(self, img, w, d, x, a, b):
        if not 56 < b - a < 205:
            return None
        mid, far = (a + b) // 2, max(0, min(12, (b - a) // 2 - 34))
        rim = np.r_[a:a + 5, b - 4:b + 1]
        if (np.isin(np.arange(mid - far, mid + far), x).any() or w[42 + d:52 + d, rim].mean() < 0.5
                or w[98 + d:108 + d, rim].mean() < 0.5 or w[71 + d:79 + d, rim].mean() > 0.3):      # it is open in between
            return None
        inner = np.concatenate([img[50 + d:56 + d, mid - 26:mid - 16], img[50 + d:56 + d, mid + 17:mid + 27]], 1)
        self.glow = float(np.median(inner[..., 2]))
        return a, b

    def _bar(self, img):
        self.frame = self._frame(img)
        a, b = (max(0, round(v)) for v in self.bar or (0, 0))
        self.flash = b > a and float(np.median(img[60:84:3, a:b].max(2))) > 195      # flashes white when hit
        hit = img[57:67:2].max(2) > 17
        if self.frame is None:
            q = self._longest(share(hit, 75, 17))
            if self.bar and q and q[1] - q[0] > self.WIDE[1] * TRACK_W and np.median(img[57:75:3, :, 2] - img[57:75:3, :, 0]) > 30:
                return self._glowing(img)
            return q
        # The frame shines through brightly: inside it you cannot tell whether the bar is there
        a, b = max(0, self.frame[0] - 3), self.frame[1] + 4
        out = hit.copy()
        out[:, a:b] = False
        parts = share(out, 75 if self.bar else 60, 17)
        q = self._longest([p for p in parts if p[1] - p[0] > 25])
        if q is None:
            return None
        rest = [p for p in parts if p != q and p[1] - p[0] > 14]
        for p in rest:                       # it continues on both sides of the frame
            if q[1] >= a - 4 and abs(p[0] - b) < 5:
                return q[0], p[1]
            if q[0] <= b + 4 and abs(p[1] - a) < 5:
                return p[0], q[1]
        if self.bar:
            w = self.bar[1] - self.bar[0]
            if q[1] >= a - 4 and q[0] < a:
                return q[0], q[0] + w
            if q[0] <= b + 4 and q[1] > b:
                return q[1] - w, q[1]
        return q

    def _glowing(self, img):
        """After an impact the whole reel bar glows red. The bar covers the bright dots at the bottom."""
        g = np.median(img[89:97].max(2), 0)
        parts = share((g < 0.7 * np.percentile(g, 80))[None], 45, 17)
        return self._longest([p for p in parts if p[0] < 900])           # it is always dark at the far right

    @classmethod
    def _spear(cls):
        """The spear above and below the reel bar, half size. Light and dark is enough: sometimes it is silver, sometimes
        red."""
        if cls.spear is None:
            p = cv2.resize(load_asset("rod_images/oppressor_spear.png", cv2.IMREAD_GRAYSCALE), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            cls.spear = p[3:22, 1:16], p[53:74, 1:16]
        return cls.spear

    def _shape(self, img):
        """How well each column matches the shape of the spear, top and bottom at the same height."""
        up, low = self._spear()
        small = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        g, k, best = small.max(2), up.shape[1] // 2, 0
        # in front of bright ground only the colour helps, in front of grey ground only the brightness
        for q in (g, np.where(self._steel(small.astype(np.int16)), g, 0).astype(np.uint8)):
            q = cv2.copyMakeBorder(q, 6, 6, k, k, cv2.BORDER_REPLICATE)
            a = cv2.matchTemplate(q[4:15 + len(up)], up, cv2.TM_CCOEFF_NORMED)       # up to 5 rows higher or lower
            b = cv2.matchTemplate(q[54:65 + len(low)], low, cv2.TM_CCOEFF_NORMED)
            n = min(len(a), len(b))
            a, b = a[:n], b[:n]
            best = np.maximum(best, np.minimum(0.5 * (a + b), np.minimum(a, b) + 0.25).max(0))
        return best

    def _tip(self, img):
        # the ground behind can be grey and narrow too, and part of the shape can be covered: both together count
        form = np.repeat(self._shape(img), 2)
        gray = cv2.blur(self._gray(img).astype(np.float32)[None], (7, 1))[0]
        s = form + 0.6 * np.maximum(gray, 0)
        if self.tip is not None:
            s = s - 0.0003 * np.abs(np.arange(len(s)) - self.tip)
        i = int(np.argmax(s))
        self.sharp = bool(form[i] > 0.66 or form[i] > 0.5 and gray[i] > 0.4)
        if form[i] + 0.6 * gray[i] < 0.62 and (self.tip is None or abs(i - self.tip) > 40 or gray[i] < 0.35):
            return None
        if not self.sharp and self.tip is not None and abs(i - self.tip) > 60 and time.perf_counter() - self.tip_t < 0.4:
            return None                      # only an effect, the fish does not jump like that
        near = np.arange(max(0, i - 7), min(len(s), i + 8))
        w = np.maximum(s[near] - 0.75 * s[i], 0)
        return float((near * w).sum() / w.sum())

    def _gray(self, img):
        """Bright, narrow and grey or red, above and below the reel bar."""
        g = img.max(2)
        out = []
        for a, b in ((20, 42), (106, 128)):
            q = g[a:b]
            low, high = beside(q, 17)
            out.append(((q > 85) & (q > low + 30) & (q > high - 25)
                        & self._steel(img[a:b])).mean(0))
        s = 0.5 * out[0] + 0.5 * out[1]
        s[832:857] -= 0.2                    # the ornament on the right always looks a little like the spear
        return s

    @staticmethod
    def _steel(p):
        b, g, r = p[..., 0], p[..., 1], p[..., 2]
        return (abs(b - g) < 32) & ((r <= b + 6) & (b - r < 60) | (r > 1.6 * g))


class Watcher(Oppressor):
    """Only looks for the frame with the "!" while another reader reads the reel bar. With other colours the Oppressor
    cannot be
        detected for certain, but the frame can: it stays in one place and keeps getting narrower."""
    def reset(self):
        super().reset()
        self.trail, self.met, self.next = [], False, 0.0

    def watch(self, t, img):
        """True as soon as a meteor is certainly coming or one has already come during this reeling."""
        if t < self.next:
            return self.met
        f = self.frame = self._frame(resize_to(img, TRACK_W, STRIP_H).astype(np.int16))
        self.next = 0.0 if f or self.met else t + 0.06            # otherwise just looking costs time with every rod
        if f and not self.met:
            x, wide = sum(f) / 2, f[1] - f[0]
            self.trail = [q for q in self.trail if t - q[0] < 0.8 and abs(q[1] - x) < 8] + [(t, x, wide)]
            self.met = len(self.trail) > 4 and self.trail[0][2] - wide > 12
        return self.met


class Verdant(BandReader):
    """Green bar between two brown ends. The fish must not touch the brown, so only the green counts. At the very
    beginning the ends are still together."""
    LOOK = [(43, 92, 113), (45, 92, 113), (43, 88, 108), (45, 86, 107), (40, 81, 102),      # still closed, so brown
            (41, 79, 99), (43, 76, 96), (43, 73, 92), (44, 70, 87)]
    EDGES = 48, 101
    WIDE = 0.05, 0.8
    STEADY = 0.25

    def _bar(self, img):
        p = img[57:96:4]
        b, g, r = p[..., 0], p[..., 1], p[..., 2]
        ends = [q for q in share((r - b > 30) & (r > g - 14) & (r > 55), 27, 15) if q[1] - q[0] > 60]
        self.shut = False
        if len(ends) >= 2:
            ends = sorted(sorted(ends, key=lambda q: q[0] - q[1])[:2])
            self.extra = max(q[1] - q[0] for q in ends)
            return ends[0][1], ends[1][0]
        if not ends:
            return None
        a, b = ends[0]
        if b - a > 150:
            self.shut = True                 # still closed
            return a, b
        if self.bar is None:
            return None
        w = self.bar[1] - self.bar[0]        # only one end visible: on which side is it green?
        lush = (g - np.maximum(r, b) > 25).mean(0)
        left, right = (float(lush[max(0, u):max(1, v)].mean()) for u, v in ((a - 22, a - 4), (b + 4, b + 22)))
        return (b, b + w) if right > left else (a - w, a)

    def _settle(self, new):
        if new is not None and self.bar is not None and new[1] - new[0] < self.WIDE[1] * TRACK_W:
            return new                       # both ends read, the green grows quickly
        return super()._settle(new)

    shut = False
    extra = 110              # each brown end is this wide, attacks can hit it

    def _tip(self, img):
        return self._slate(img)


class Luminescent(BandReader):
    """White bar that turns blue and gets smaller. When the fish is outside, it is almost transparent."""
    WIDE = 0.1, 0.8
    STEADY = 0.2

    def _bar(self, img):
        p = img[57:96:4]
        q = self._longest(share(self._mine(p), 45, 9))
        return q if q or self.bar is None or self.tipped is None else self._ghost(p)

    @staticmethod
    def _mine(p):
        return (p.max(2) > 150) & (p[..., 0] > p[..., 1] - 8) & (p[..., 0] > p[..., 2] - 8)

    def _ghost(self, p):
        """Transparent bar: a little redder and lighter than the empty reel bar, with an edge on the left and right."""
        f = np.median(p[..., 2] + 0.5 * p[..., 1], 0)
        f = np.pad(cv2.medianBlur(f.astype(np.float32)[None], 5)[0], 12, constant_values=float(np.percentile(f, 10)))
        near = np.stack([np.roll(f, -k) for k in (4, 7, 10)]).min(0), np.stack([np.roll(f, k) for k in (4, 7, 10)]).max(0)
        up = (near[0] - near[1])[12:-12]                       # rise to the right
        near = np.stack([np.roll(f, k) for k in (4, 7, 10)]).min(0), np.stack([np.roll(f, -k) for k in (4, 7, 10)]).max(0)
        down = (near[0] - near[1])[12:-12]
        w0 = self.bar[1] - self.bar[0]
        best = None
        for w in range(round(0.9 * w0), min(round(0.8 * TRACK_W), round(1.35 * w0)), 3):
            s = np.minimum(up[:TRACK_W - w], np.maximum(down[w:], np.maximum(down[w - 2:-2], 0)))
            i = int(np.argmax(s))
            v = s[i] - 0.03 * abs(w - w0)
            if best is None or v > best[0]:
                best = v, i, i + w
        return best[1:] if best and best[0] > 14 else None

    def _tip(self, img):
        return self._slate(img)


class Maelstrom(Luminescent):
    """Lilac bar with a gradient, stronger on the left. It grows at the start. The charge display hangs above it."""
    LOOK = [(254, 190, 180)] * 9

    @staticmethod
    def _mine(p):
        return (p[..., 0] > 200) & (p[..., 0] - p[..., 2] > 25) & (p[..., 1] > p[..., 2] - 6)

    def _ghost(self, p):
        """When the fish is outside, the bar is dark red and transparent, while the empty reel bar is bluish."""
        b, g, r = p[..., 0], p[..., 1], p[..., 2]
        return self._longest(share((r - g > 4) & (b - r < 5) & (r < 150), 45, 25)) or super()._ghost(p)

    def _tip(self, img):
        # dark fish marker, the charge display is often behind its top: the bottom counts
        g = img.max(2)[100:114]
        side = beside(g, 13)[0]
        inner = img[58:94].max(2)
        deep = beside(inner, 13)[0] - inner
        s = 0.6 * ((g < 62) & (side > g + 12)).mean(0) + 0.4 * (deep > 5).mean(0)
        # On a dark background only its light edge remains: two thin lines
        q = np.concatenate([img[58:94:2], img[100:112]]).max(2)
        line = q - beside(q, 4)[1] > 22
        line = line | np.roll(line, 1, 1) | np.roll(line, -1, 1)
        rim = (np.roll(line, 6, 1) & np.roll(line, -6, 1) & (q < 75)).mean(0)
        return peak(np.maximum(s, 0.9 * rim), self.tip, 0.42)


class Noiseform(BandReader):
    """Dark, see-through reel bar with bright leaves behind it. The bar always has the same width, is green or white, and
    almost
        see-through when the fish is outside. What is clearly recognisable are its black edges and the small arrow
    inside that
        shows where it is going."""
    LONG = 309               # this is how wide the bar is
    ARROWS = 266, 42         # centre of the arrow to the right and to the left, from the left end of the bar
    EDGES = 48, 101
    forms = None

    @classmethod
    def _forms(cls):
        if cls.forms is None:
            half = [cv2.resize(load_asset("rod_images/noiseform_%s.png" % q, cv2.IMREAD_GRAYSCALE), None, fx=0.5, fy=0.5,
                               interpolation=cv2.INTER_AREA) for q in ("pole", "arrow")]
            # the line above and below the reel bar, the arrow in both directions
            cls.forms = half[0][3:13], half[0][42:51], half[1], half[1][:, ::-1].copy()
        return cls.forms

    @staticmethod
    def _match(g, form):
        k = form.shape[1] // 2
        g = cv2.copyMakeBorder(g, 0, 0, k, form.shape[1] - 1 - k, cv2.BORDER_REPLICATE)
        return np.repeat(cv2.matchTemplate(g, form, cv2.TM_CCOEFF_NORMED).max(0), 2)

    def _arrow(self, img):
        """For each left end of the bar, how well an arrow lies in the right place."""
        g = cv2.resize(np.clip(img[51:98].max(2), 0, 255).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        n, out = TRACK_W - self.LONG + 1, []
        for form, at in zip(self._forms()[2:], self.ARROWS):
            out.append(self._match(g, form)[at:at + n])
        return out

    def _rims(self, img):
        """The same for the edges: dark line, behind it the brighter bar."""
        g = np.concatenate([img[51:54], img[57:93:3], img[96:99]]).astype(np.float32).mean(2)      # at the top and bottom it sticks out beyond the fields of the minigame
        w = np.r_[np.full(3, 2.0), np.full(12, 0.5), np.full(3, 2.0)] / 18
        at = np.arange(TRACK_W)

        def far(k):
            return g[:, np.clip(at + k, 0, TRACK_W - 1)]
        line = np.minimum(np.minimum(far(-1), g), far(1))
        ends = []
        for d in (1, -1):
            inside = (far(d * 6) + far(d * 8) + far(d * 10)) / 3
            outside = (far(-d * 6) + far(-d * 8) + far(-d * 10)) / 3
            ends.append(w @ (np.clip(inside - line, -12, 24) + 0.5 * np.clip(inside - outside, -24, 24)
                             + 0.3 * np.clip(outside - line, -5, 12)))
        n = TRACK_W - self.LONG + 1
        return cv2.blur((np.minimum(ends[0][:n], 30) + np.minimum(np.pad(ends[1], (0, 1))[self.LONG:self.LONG + n], 30))[None], (3, 1))[0]

    def _bar(self, img):
        self.seen = img                                  # for the minigame
        if self.middle and self.bar is None:             # only check whether it is this rod: that has to be quick
            i = (TRACK_W - self.LONG) // 2
            return (float(i), float(i + self.LONG)) if self._both(img, i) else None
        rims, arrow = self._rims(img), np.maximum(*self._arrow(img))
        rims[:5], rims[-5:] = np.maximum(rims[:5], 30), np.maximum(rims[-5:], 30)      # at the end of the reel bar one edge is missing
        s = rims + 45 * np.clip(arrow, 0, 1) + 150 * np.clip(arrow - 0.75, 0, 0.2)     # a clear arrow is unmistakable
        if self.bar is not None:
            s = s - np.minimum(0.07 * np.abs(np.arange(len(s)) - self.bar[0]), 20)
        i = int(np.argmax(s))
        near = self.bar is not None and abs(i - self.bar[0]) < 90
        if self.bar is not None and not near and arrow[i] < 0.75:
            return None                      # the arrow is on the black field right now: better nothing for a moment than a wrong position
        if arrow[i] > 0.75 and rims[i] > 5 or rims[i] > 42 and rims[i] + 45 * arrow[i] > 62 or near and s[i] > 45:
            return float(i), float(i + self.LONG)
        return None

    def _tip(self, img):
        up, low = self._forms()[:2]
        g = cv2.resize(np.clip(img.max(2), 0, 255).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        a, b = self._match(g[11:25], up), self._match(g[50:63], low)
        s = np.minimum(0.5 * (a + b), np.minimum(a, b) + 0.25)
        if self.tip is not None:
            s = s - 0.0004 * np.abs(np.arange(len(s)) - self.tip)
        i = int(np.argmax(s))
        self.sharp = bool(s[i] > 0.66)
        if s[i] < 0.5:
            return None
        near = np.arange(max(0, i - 5), min(len(s), i + 6))
        w = np.maximum(s[near] - s[i] + 0.15, 0)
        return float((near * w).sum() / w.sum())

    def like(self, img, bar, tip):
        """At the start there is an arrow on both sides of the bar. No other rod has that, the colour does not matter."""
        return self.sharp and self._both(img, round(bar[0]))

    def _both(self, img, i):
        for form, at in zip(self._forms()[2:], self.ARROWS):
            p = img[51:98, max(0, i + at - 36):i + at + 37].max(2)
            p = cv2.resize(np.clip(p, 0, 255).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            if p.shape[1] < form.shape[1] or cv2.matchTemplate(p, form, cv2.TM_CCOEFF_NORMED).max() < 0.7:
                return False
        return True


BANDS = {"Noiseform Rod": Noiseform, "Oppressor": Oppressor, "Pinion's Aria": Pinion, "Halibut Harpoon": Halibut, "Verdant Oath": Verdant,
         "Luminescent Oath": Luminescent, "Maelstrom": Maelstrom, "Onirifalx": Onirifalx}
