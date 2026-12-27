"""Readers for rods with their own reel bar, where the bar is recognised by colour and structure (not by a fixed
picture).

All sizes in units of the reel bar: area 1036 x 150, the middle of the reel bar is in row 75."""
import time

import cv2
import numpy as np

from vision import STRIP_H, TRACK_W, AnyReader, Reel, resize_to, runs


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
        if not started and (bar is None or tip is None or not bar[0] - 20 < tip < bar[1] + 20 or self.middle and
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
        self.strip = min(no_bar, no_tip) < 0.1 and no_bar < self.NO_BAR and no_tip < self.NO_TIP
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


class Oppressor(BandReader):
    """Black reel bar with a grid, grey cylinder as bar, silver spear as fish marker. After an impact everything is red.
    """
    NO_BAR = 0.7             # during an impact everything is covered for a moment
    LOOK = [(108, 92, 77), (125, 108, 93), (142, 125, 110), (149, 133, 116), (142, 127, 110),
            (129, 113, 98), (110, 95, 83), (85, 74, 65), (65, 58, 51)]
    EDGES = 48, 48           # at the bottom the cylinder fades into black
    WIDE = 0.2, 0.75

    def reset(self):
        super().reset()
        self.frame, self.glow = None, 0.0        # frame around the "!": left, right; how brightly it glows inside
        self.lift, self.sure = 0, 0              # how many rows lower than usual it is, and how often it was there

    def _frame(self, img):
        """The white frame that is about to be hit. Only its corners are white. Depending on the resolution and the
        ground behind
                the bar, its height is measured a little differently, so the frame is also searched for above and
        below."""
        w = img.min(2) > 195
        many = w.sum(1) > 15
        for d in sorted(range(-24, 25, 2), key=lambda d: abs(d - self.lift)):
            if self.sure > 7 and abs(d - self.lift) > 2:
                break                        # the height is settled, anything white elsewhere is not a frame
            if many[41 + d:47 + d].any() and many[103 + d:109 + d].any():
                f = self._corners(img, w, d)
                if f:
                    self.lift, self.sure = d, self.sure + 1 if abs(d - self.lift) < 3 else 1
                    return f
        return None

    def _corners(self, img, w, d):
        x = np.flatnonzero(np.minimum(w[41 + d:47 + d].max(0), w[103 + d:109 + d].max(0)))
        if len(x) < 16 or not 56 < x[-1] - x[0] < 205:
            return None
        a, b = int(x[0]), int(x[-1])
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

    def _tip(self, img):
        g = img.max(2)
        out = []
        for a, b in ((20, 42), (106, 128)):
            q = g[a:b]
            low, high = beside(q, 17)
            out.append(((q > 85) & (q > low + 30) & (q > high - 25)
                        & self._steel(img[a:b])).mean(0))
        s = 0.5 * out[0] + 0.5 * out[1]
        s[832:857] -= 0.2                    # the ornament on the right always looks a little like the spear
        return peak(s, self.tip, 0.35)

    @staticmethod
    def _steel(p):
        b, g, r = p[..., 0], p[..., 1], p[..., 2]
        return (abs(b - g) < 32) & ((r <= b + 6) & (b - r < 60) | (r > 1.6 * g))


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


BANDS = {"Oppressor": Oppressor, "Pinion's Aria": Pinion, "Halibut Harpoon": Halibut, "Verdant Oath": Verdant,
         "Luminescent Oath": Luminescent, "Maelstrom": Maelstrom, "Onirifalx": Onirifalx}
