"""Image recognition: works only on screenshots (BGR) of the content of the Roblox window.

All pixel sizes are for a window content of 2560x1377. At other resolutions the area is converted to this size before
it is evaluated."""
from pathlib import Path

import cv2
import numpy as np

REF_W, REF_H = 2560.0, 1377.0
TRACK_W, STRIP_H = 1036, 150          # dark reel bar: width, height of the area
BAR_H = 53.0                          # height of the white bar
KNOWN = {(2560, 1377): (1.0, 1181.0)} # window size -> (scale, middle of the reel bar y)
# Measured for real, so that the reel bar is read there at once and does not have to be searched first
PLACES = {(1920, 1080): (0.75, 924.5), (1920, 1017): (0.75, 869.0)}
SHAKES = {(1920, 1080): (0.9,)}       # size of the SHAKE button, measured for real
LINE_BGR = np.array([91, 74, 66])     # colour of the fish marker


def guess_scales(w, h, tol=0.01):
    """Possible scales of the game interface: by height, by width or a fixed pixel size (like the hotbar). Almost equal
    ones are merged."""
    out = []
    for s in (h / REF_H, w / REF_W, 1.0):
        if all(abs(s / o - 1) >= tol for o in out):
            out.append(s)
    return out


def resize_to(img, w, h):
    if img.shape[1] == w and img.shape[0] == h:
        return img
    down = img.shape[0] > h
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if down else cv2.INTER_LINEAR)


def is_white(px, lo=212, spread=22):
    px = px.astype(np.int16)
    mn = px.min(-1)
    return (mn > lo) & (px.max(-1) - mn < spread)


class Reel:
    """Result of one frame. All x values: 0..1 along the reel bar."""
    __slots__ = ("line", "left", "right", "white", "sure", "styled")

    def __init__(self, line, left, right, white, sure=False, styled=False):
        self.line, self.left, self.right, self.white = line, left, right, white
        self.sure = sure   # clear enough to start a reeling
        # starting position of a rod with a colourful bar (e.g. red with a green middle)
        self.styled = styled

    @property
    def center(self):
        return None if self.left is None else (self.left + self.right) / 2


class ReelReader:
    """Reads bar and fish. Remembers the bar width of the current rod."""
    any = False
    own = False            # True: keeps bar and fish by itself, needs no Keeper

    def __init__(self, w, h, scale, cy):
        self.args = w, h, scale, cy
        self.s = 1.0           # read() converts to unit size
        self.half = STRIP_H // 2
        dx, dy = TRACK_W / 2 * scale, self.half * scale
        x0, y0 = max(0, round(w / 2 - dx)), round(cy - dy)
        self.full_h = round(2 * dy)
        # (left, top, right, bottom) relative to the window content
        self.box = (x0, y0, w - x0, min(h, y0 + self.full_h))
        self.reset()

    def reset(self):
        self.cy = self.half
        self.width = None      # bar width in px
        self.wing = None       # colour of the bar ends for colourful rods
        self.score = 0.0
        self.track = None      # colour of the reel bar right beside the bar
        self.span = None       # last edges of a colourful bar
        self.last_left = None
        self.strip = False     # reel bar certainly there in the last picture?
        self.strip_ok = False  # reel bar ever detected since reset()?

    def fresh(self):
        """New reader for the same spot, without the last measurements."""
        return type(self)(*self.args)

    def _strip(self, img):
        """The reel bar has an upper and lower edge over its whole width. Water, text and hotbar never have that:
        measured 0.93..1 against 0..0.71."""
        for d in (0, -2, 2, -4, 4):
            p, q, r, s = (self._rows(img, d + a, d + b) for a, b in
                          ((-21, -16), (-32, -27), (17, 22), (28, 33)))
            if not all(map(len, (p, q, r, s))):
                continue
            p, q, r, s = (v.mean(0, dtype=np.float32) for v in (p, q, r, s))
            step = np.minimum(np.abs(p - q).max(1), np.abs(r - s).max(1))
            if (step > 8).mean() > 0.8:
                return True
        return False

    def read(self, img):
        """img = area self.box. None = no reeling right now."""
        missing = self.full_h - img.shape[0]
        if missing > 0:        # area sticks out of the window at the bottom
            img = cv2.copyMakeBorder(img, 0, missing, 0, 0, cv2.BORDER_REPLICATE)
        img = resize_to(img, TRACK_W, STRIP_H)
        n = TRACK_W
        white = is_white(img)
        self._find_row(white, n)
        line = self._find_line(img)
        bar, is_wh = self._white_bar(white, line, n)
        sure = line is not None and is_wh and bar[0] < line < bar[1] \
            and self._sharp(img, line)
        tinted = self.wing is not None or self.width is None
        if line is not None and bar is None and tinted:
            self._row_from_line(img, line)
        self.strip = self._strip(img)
        if not self.strip and bar is None and (tinted or self.strip_ok):
            return None            # only water or text, no reel bar
        self.strip_ok |= self.strip
        if line is None:
            return None
        if not self._stands_out(img, line):
            return None            # e.g. wood grain in a similar colour
        styled = False
        if bar is None and tinted:
            img = self._without_line(img, line)
        if bar is not None:
            self.wing = None       # white bar: a perfectly normal rod
        elif self.wing is not None:
            bar = self._wing_bar(img) or self._free_bar(img, line, self.span)
            if bar is None:
                return Reel(line / n, None, None, False)
        if bar is None:
            fresh = self.width is None
            bar = self._tinted_bar(img, line, n)
            styled = fresh and bar is not None and self.score > 8 \
                and abs(line - n / 2) < 0.02 * n and self._solid(img, bar)
            if fresh and not styled:
                # Joined in the middle of reeling: the bar is somewhere
                free = self._free_bar(img, line)
                if free:
                    bar, styled, self.width = free, True, free[1] - free[0]
            if styled:
                self._keep(img, bar)
        if bar is None:
            return Reel(line / n, None, None, False)
        self.last_left = bar[0]
        return Reel(line / n, bar[0] / n, bar[1] / n, is_wh, sure, styled)

    def _find_row(self, white, n):
        """Follow the height of the white bar (it slides in at the start)."""
        ys = np.flatnonzero(white.sum(1) > 0.05 * n)
        if len(ys) and 38 * self.s < ys[-1] - ys[0] + 1 < 66 * self.s:
            cy = (ys[0] + ys[-1]) / 2
            if abs(cy - self.half) < 20 * self.s:   # the reel bar is almost always at the same height
                self.cy = cy

    def _without_line(self, img, line):
        """Paint over the fish marker so that it does not disturb the colour of the bar."""
        g, c, n = round(10 * self.s), round(line), img.shape[1]
        a, b = max(1, c - g), min(n - 1, c + g + 1)
        if b <= a:
            return img
        t = np.linspace(0, 1, b - a, dtype=np.float32)[None, :, None]
        out = img.copy()
        out[:, a:b] = img[:, a - 1:a] * (1 - t) + img[:, b:b + 1] * t
        return out

    def _row_from_line(self, img, line):
        """Without a white bar: read the exact height of the reel bar from the fish marker."""
        c = round(line)
        col = img[:, max(0, c - 1):c + 2].astype(np.int16).mean(1)
        ys = np.flatnonzero(np.abs(col - LINE_BGR).max(1) < 28)
        ys = ys[np.abs(ys - self.half) < 58 * self.s]
        if len(ys) > 30 * self.s and 77 * self.s < ys[-1] - ys[0] + 1 < 87 * self.s:
            self.cy = (ys[0] + ys[-1]) / 2

    def _rows(self, img, a, b):
        lo, hi = round(self.cy + a * self.s), round(self.cy + b * self.s)
        return img[max(0, lo):max(0, hi)]

    def _find_line(self, img):
        # The fish marker is taller than the bar and has one colour throughout.
        rows = self._rows(img, -34, 35).astype(np.int16)
        if len(rows) < 50 * self.s:
            return None
        hit = np.abs(rows - LINE_BGR).max(2) < 24
        # Some rods make a "slash": a red line crosses the fish marker.
        # Then the ends must be right and something may be missing in the middle.
        k = len(rows) // 4
        ends = np.minimum(hit[:k].mean(0), hit[-k:].mean(0)) > 0.7
        for ok in (hit.mean(0) > 0.85, ends & (hit.mean(0) > 0.45)):
            best = None
            for a, b in runs(ok):
                if 4 * self.s <= b - a <= 20 * self.s \
                        and (best is None or b - a > best[1] - best[0]):
                    best = (a, b)
            if best:
                break
        return None if best is None else (best[0] + best[1] - 1) / 2

    def _sharp(self, img, line):
        """Real fish marker in the white bar: white directly to the left and right of it."""
        d = round(11 * self.s)
        c = round(line)
        if c - d < 0 or c + d >= img.shape[1]:
            return False
        rows = self._clean_rows(img)      # without the grey arrows
        return bool(is_white(rows[:, [c - d, c + d]]).mean(0).min() > 0.8)

    def _stands_out(self, img, line):
        """The fish marker stands out from its surroundings on both sides."""
        d, c, n = round(11 * self.s), round(line), img.shape[1]
        # edge (without arrows) and middle of the reel bar: one of the two is enough
        parts = [p.astype(np.float32).mean(0)
                 for p in (self._clean_rows(img), self._rows(img, -14, 15))]
        return all(max(np.abs(p[x] - p[c]).max() for p in parts) > 12
                   for x in (c - d, c + d) if 0 <= x < n)

    def _clean_rows(self, img):
        # rows above and below the arrows, but inside the reel bar
        return np.concatenate([self._rows(img, -21, -17), self._rows(img, 18, 21)])

    def _white_bar(self, white, line, n):
        rows = self._clean_rows(white)
        if not len(rows):
            return None, False
        row = rows.mean(0) > 0.6
        if line is not None:   # the fish marker interrupts the bar
            g = round(9 * self.s)
            c = round(line)
            a, b = max(0, c - g), min(n, c + g + 1)
            if row[max(0, a - 2):a].any() and row[b:b + 2].any():
                row[a:b] = True
        best = None
        rs = runs(row)
        merged = []
        for a, b in rs:        # close small gaps
            if merged and a - merged[-1][1] <= 20 * self.s:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        for a, b in merged:
            if b - a > 0.03 * n and (best is None or b - a > best[1] - best[0]):
                best = (a, b)
        if best is None:
            return None, False
        # check the height so that e.g. white snow does not count as a bar
        cols = white[:, best[0]:best[1]].mean(1) > 0.5
        if not 38 * self.s < cols.sum() < 66 * self.s:
            return None, False
        w = best[1] - best[0]
        # a fish marker exactly on the edge covers a few pixels: use the old width
        if self.width and abs(w - self.width) < 16 * self.s and line is not None:
            if abs(line - best[1]) < 16 * self.s:
                best = (best[0], best[0] + self.width)
            elif abs(line - best[0]) < 16 * self.s:
                best = (best[1] - self.width, best[1])
        else:
            self.width = w
        return best, True

    def _solid(self, img, bar):
        """Both ends of the bar have one colour, the same one, and clearly differ from the reel bar beside them."""
        rows = self._clean_rows(img).astype(np.float32)
        k, (a, b), n = round(8 * self.s), bar, img.shape[1]
        if b - a < 8 * k or a < 0 or b > n:
            return False
        p, q = rows[:, a + k:a + 3 * k], rows[:, b - 3 * k:b - k]
        wing = (p.mean((0, 1)) + q.mean((0, 1))) / 2
        # At the edge of the reel bar there is no "beside": one side must be enough
        out = [rows[:, u:v].mean((0, 1)) for u, v in ((a - 3 * k, a - k), (b + k, b + 3 * k))
               if u >= 0 and v <= n]
        if not out or not self._tall(img, a + k, a + 3 * k, b - 3 * k, b - k):
            return False
        return max(np.abs(p.mean(0) - wing).max(), np.abs(q.mean(0) - wing).max()) < 20 \
            and min(np.abs(o - wing).max() for o in out) > 28

    def _wing_bar(self, img):
        """Colourful bar: two ends of the same colour, a zone may open and grow in between. Only the outer edges are
        wanted."""
        n = img.shape[1]
        col = self._clean_rows(img).astype(np.float32).mean(0)
        found = []
        for a, b in runs(np.abs(col - self.wing).max(1) < 24):
            if found and a - found[-1][1] <= 20 * self.s:
                found[-1][1] = b       # the fish marker splits one end
            else:
                found.append([a, b])
        found = [p for p in found if p[1] - p[0] > 0.03 * n]
        if not found:
            return None
        left, right = found[0][0], found[-1][1]
        if max(abs(left - self.span[0]), abs(right - self.span[1])) > 0.12 * n:
            return None
        self.span = left, right
        for a, b in (found[0], found[-1]):     # the colour may change slowly
            self.wing += 0.05 * (col[a + 4:b - 4].mean(0) - self.wing)
        return left, right

    def _tall(self, img, *cols):
        """The bar sticks out below the reel bar: the same colour must still be there. Otherwise it is only the dark reel
        bar. (There is a glowing edge at the top, it is no use for telling them apart.)"""
        for a, b in (cols[:2], cols[2:]):
            p, q = (self._rows(img, *v)[:, a:b].astype(np.float32).mean((0, 1))
                    for v in ((23, 25), (18, 21)))
            if np.abs(p - q).max() > 20:
                return False
        return True

    def _keep(self, img, bar):
        """Remember colour and position of the bar ends."""
        k = round(8 * self.s)
        self.wing = self._clean_rows(img)[:, bar[0] + k:bar[0] + 3 * k] \
            .astype(np.float32).mean((0, 1))
        self.span = bar
        rows = self._clean_rows(img).astype(np.float32)
        out = [rows[:, u:v] for u, v in ((bar[0] - 3 * k, bar[0] - k), (bar[1] + k, bar[1] + 3 * k))
               if u >= 0 and v <= img.shape[1]]
        if out:
            self.track = np.concatenate(out, 1).mean((0, 1))

    def _free_bar(self, img, line, near=None):
        """Colourful bar without prior knowledge of colour and width. Needed because some rods change colour (brown ->
        red) when it goes badly."""
        n, k = img.shape[1], round(6 * self.s)
        col = self._clean_rows(img).astype(np.float32).mean(0)
        c, g = round(line), round(10 * self.s)
        a, b = max(1, c - g), min(n - 1, c + g + 1)
        t = np.linspace(0, 1, b - a)[:, None]         # paint over the fish marker
        col[a:b] = col[a - 1] * (1 - t) + col[b] * t
        cs = np.vstack([np.zeros((1, 3), np.float32), np.cumsum(col, 0)])
        m = (cs[k:] - cs[:-k]) / k                    # m[i] = average from pixel i
        edge = np.zeros(n + 1)
        edge[k:n - k + 1] = np.abs(m[k:] - m[:-k]).max(1)
        spots = [a + int(np.argmax(edge[a:b])) for a, b in runs(edge > 14)]
        spots = sorted(sorted(spots, key=lambda p: -edge[p])[:16])
        if near:                                      # bar is at the very edge
            spots = [0] + spots + [n]
        best = None
        for left in spots:
            for right in spots:
                w = right - left
                if not 0.12 * n < w < 0.85 * n:
                    continue
                if near is None:
                    cost = -w                         # outermost pair around the fish marker
                    if not left <= line <= right:
                        continue
                else:
                    cost = abs(w - (near[1] - near[0]))   # the width never jumps
                    if cost > 0.06 * n or abs(left - near[0]) > 0.14 * n:
                        continue
                if (best is None or cost < best[0]) and self._solid(img, (left, right)):
                    if near and self.track is not None:
                        q = self._clean_rows(img)[:, left + k:left + 3 * k].mean((0, 1))
                        if np.abs(q - self.track).max() < 25:
                            continue                  # that is the reel bar itself
                    best = cost, left, right
        best = best and best[1:]
        if best and near:
            self._keep(img, best)
        return best

    def _tinted_bar(self, img, line, n):
        """Fish outside: the bar is tinted and half transparent. Looks for two edges with the same colour in between."""
        rows = self._clean_rows(img)
        if not len(rows):
            return None
        col = rows.astype(np.float32).mean(0)
        c = round(line)
        g = round(10 * self.s)
        a, b = max(0, c - g), min(n, c + g + 1)
        if a > 0 and b < n:    # paint over the fish marker
            t = np.linspace(0, 1, b - a)[:, None]
            col[a:b] = col[a - 1] * (1 - t) + col[b] * t
        k = max(3, round(6 * self.s))
        pad = np.pad(col, ((k, k), (0, 0)), mode="edge")
        cs = np.vstack([np.zeros((1, 3), np.float32), np.cumsum(pad, 0)])
        m = (cs[k:] - cs[:-k]) / k            # m[i] = average from pixel i-k
        before, after = m[:n + 1], m[k:k + n + 1]
        edge = np.abs(after - before).max(1)  # colour jump at position 0..n
        edge[:k] = edge[-k:] = 0

        if self.width is None:                # start: bar is in the middle
            hw = np.arange(round(0.02 * n), round(0.43 * n))
            L, R = n // 2 - hw, n // 2 + hw
        else:
            L = np.arange(0, n - self.width + 1)
            R = L + self.width
        # The outer edges of the reel bar have no "before": one edge is enough there
        el = np.where(L < k, edge[R], edge[L])
        er = np.where(R > n - k, edge[L], edge[R])
        inside = np.abs(after[np.minimum(L, n - k)] - before[R]).max(1)
        score = np.minimum(el, er) - 0.7 * inside
        if self.last_left is not None:
            score = score - 40 * np.abs(L - self.last_left) / n
        i = int(np.argmax(score))
        if score[i] < 7:
            return None
        if self.width is None:
            # Colourful middle in the bar: the outermost pair of edges counts where
            # both ends have one and the same colour.
            for a, b in reversed(runs(score > 7)[-12:]):
                p = a + int(np.argmax(score[a:b]))
                if self._solid(img, (int(L[p]), int(R[p]))):
                    i = p
                    break
        self.score = float(score[i])
        if self.width is None:
            self.width = int(R[i] - L[i])
        return int(L[i]), int(R[i])


class RedReader(ReelReader):
    """When the fish is beside the bar, the game tints it brown to dark red. Then it is hardly lighter than the reel bar,
    and the empty reel bar beside it looks like a bar itself. Only this colour counts here."""

    def read(self, img, wide=None):
        """wide = known bar width (0..1). None = no red bar beside the fish."""
        missing = self.full_h - img.shape[0]
        if missing > 0:
            img = cv2.copyMakeBorder(img, 0, missing, 0, 0, cv2.BORDER_REPLICATE)
        img = resize_to(img, TRACK_W, STRIP_H)
        n = TRACK_W
        px = img.astype(np.int16)
        red = (px[..., 2] - np.maximum(px[..., 0], px[..., 1]) > 11) & (px[..., 2] > 45) & (px[..., 2] < 150)
        if red.mean() < 0.03:
            return None
        rows = red[:, ::4].mean(1)
        mid = self.half
        best = None
        for d in range(-16, 17, 2):              # the reel bar is not always exactly at the remembered height
            a, b = mid + d - 24, mid + d + 24
            if a < 6 or b > STRIP_H - 6:
                continue
            v = rows[a:b].mean() - max(rows[a - 6:a - 2].mean(), rows[b + 2:b + 6].mean())
            if best is None or v > best[0]:
                best = v, d
        if best is None:
            return None
        d = best[1]
        # The bar sticks out above and below the reel bar. A reel bar that is merely red does not.
        full = np.minimum(np.minimum(red[mid + d - 25:mid + d - 21].mean(0), red[mid + d + 20:mid + d + 24].mean(0)),
                          red[mid + d - 14:mid + d + 14].mean(0)) > 0.45
        full = cv2.morphologyEx(np.pad(full.astype(np.uint8), 80)[None], cv2.MORPH_CLOSE,
                                np.ones((1, 71), np.uint8))[0][80:-80]     # arrow, slash
        parts = [p for p in runs(full > 0) if p[1] - p[0] > 0.1 * n]
        if len(parts) != 1:
            return None
        left, right = parts[0]
        w = right - left
        if not 0.1 * n < w < 0.85 * n or wide and abs(w / n - wide) > 0.07:
            return None
        core = px[mid + d - 14:mid + d + 14, left + 8:right - 8].reshape(-1, 3)
        if (np.abs(core - np.median(core, 0)).max(1) < 14).mean() < 0.6:
            return None                          # patterned: this is something else
        line = self._find_line(img)
        if line is None or left - 4 < line < right + 4:
            return None
        return Reel(line / n, left / n, right / n, False, False, True)


class AnyReader(ReelReader):
    """Reads reel bars in any colour and with effects (rainbow, glow, patterns, sparks).

    Looks not at colours but at the shape, which is the same for all rods: the bar sticks out a few pixels above and
    below the reel bar, the fish marker clearly further."""
    any = True

    def __init__(self, w, h, scale, cy):
        super().__init__(w, h, scale, cy)

    def reset(self):
        super().reset()
        self.line = None
        self.widths = []
        self.contrast = 0.0
        self.loose = False       # edge of the reel bar not visible (dark background), but bar and fish are

    def _frame(self, img):
        """Share of the width that has an edge at the top and bottom, and the shift for it."""
        best = 0.0, 0
        for d in (0, -2, 2, -4, 4):
            p, q, r, s = (self._rows(img, d + a, d + b).mean(0, dtype=np.float32) for a, b in
                          ((-21, -16), (-32, -27), (17, 22), (28, 33)))
            step = np.minimum(np.abs(p - q).max(1), np.abs(r - s).max(1))
            best = max(best, (float((step > 8).mean()), -abs(d), d))
        return best[0], best[-1]

    def read(self, img):
        missing = self.full_h - img.shape[0]
        if missing > 0:
            img = cv2.copyMakeBorder(img, 0, missing, 0, 0, cv2.BORDER_REPLICATE)
        img = resize_to(img, TRACK_W, STRIP_H)
        part, _ = self._frame(img)
        self.strip = part > (0.72 if self.strip_ok else 0.86)
        n = TRACK_W
        line = self._tall_line(img)
        if line is None:
            return None
        bar = self._lip_bar(img, line)
        if not self.strip:
            # At night the reel bar is as dark as the background. At the start fish and bar are exactly in the
            # middle: that still makes it recognisable.
            if bar is None or self.contrast < 25:
                return None
            if not self.loose and not self.strip_ok and max(abs(line / n - 0.5), abs(sum(bar) / 2 / n - 0.5)) > 0.012:
                return None
            self.loose = True
        self.strip_ok = True
        self.line = line
        if bar is None:
            return Reel(line / n, None, None, False)
        self.span = bar
        return Reel(line / n, bar[0] / n, bar[1] / n, False, False, True)

    def _tall_line(self, img):
        """Vertical fish marker that sticks out equally far above and below the bar."""
        top, low = (self._rows(img, a, b).astype(np.float32) for a, b in ((-38, -29), (30, 39)))
        body = self._rows(img, -38, 39).astype(np.float32)
        k = 7
        blur = lambda q: cv2.blur(q.mean(0)[None], (k, 1), borderType=cv2.BORDER_REPLICATE)[0]
        t, l = blur(top), blur(low)
        n, d = len(t), 13

        def stands(q):
            pad = np.pad(q, ((d, d), (0, 0)), mode="edge")
            return np.minimum(np.abs(q - pad[:n]).max(1), np.abs(q - pad[2 * d:]).max(1))
        rough = cv2.blur(body.std(0).max(1)[None], (k, 1))[0]        # the fish marker has one colour from top to bottom
        usual = np.minimum(np.abs(t - LINE_BGR).max(1), np.abs(l - LINE_BGR).max(1))
        score = np.minimum(np.minimum(stands(t), stands(l)), 60) - 0.6 * np.abs(t - l).max(1) - 0.8 * rough
        score += np.clip(30 - usual, 0, 30) * 0.7                    # it usually has the common colour
        if self.line is not None:
            score -= 60 * np.minimum(np.abs(np.arange(n) - self.line) / n, 0.3)
        i = int(np.argmax(score))
        if score[i] < 6:
            return None
        a, b = max(0, i - 9), min(n, i + 10)                          # middle more exactly
        w = np.clip(score[a:b] - score[i] * 0.6, 0, None)
        return float((np.arange(a, b) * w).sum() / w.sum()) if w.sum() > 0 else float(i)

    def _lip_bar(self, img, line):
        """Read the edges of the bar from the strips where only the bar sticks out of the reel bar."""
        n = img.shape[1]
        parts = []
        for (a, b), (c, d) in (((-26, -23), (-33, -30)), ((23, 26), (30, 33))):
            p, q = (self._rows(img, *v).astype(np.float32).mean(0) for v in ((a, b), (c, d)))
            parts.append(np.minimum(np.abs(p - q).max(1), 60))
        s = (parts[0] + parts[1]) / 2 + np.minimum(*parts) / 2
        a, b = max(1, round(line) - 11), min(n - 1, round(line) + 12)
        s[a:b] = np.linspace(s[a - 1], s[b], b - a)                   # the fish marker disturbs here
        s = cv2.blur(s[None], (7, 1), borderType=cv2.BORDER_REPLICATE)[0]
        lo, hi = np.percentile(s, (12, 90))
        self.contrast = float(hi - lo)
        if hi - lo < 7:
            return None
        cs = np.concatenate([[0], np.cumsum(s - (lo + 0.42 * (hi - lo)))])
        # connected piece with the largest sum
        low = np.minimum.accumulate(cs)
        right = int(np.argmax(cs - low))
        left = int(np.argmin(cs[:right + 1]))
        w = right - left
        known = float(np.median(self.widths)) if len(self.widths) >= 3 else None
        inner = 6 < left and right < n - 6
        if known and abs(w - known) > 0.05 * n:
            # A piece is missing or too much: slide the known width to the best position
            k = round(known)
            pos = np.arange(0, n - k + 1)
            fit = (cs[pos + k] - cs[pos]) / k
            if self.span:
                fit = fit - 25 * np.abs(pos - self.span[0]) / n
            if 0.05 * n < w < 0.9 * n:
                self.odd = getattr(self, "odd", 0) + 1
                if self.odd > 12:                                      # the bar really has grown
                    self.widths, self.odd = [w], 0
            left = int(pos[np.argmax(fit)])
            return left, left + k
        self.odd = 0
        if not 0.05 * n < w < 0.9 * n:
            return None
        if inner or not known:
            self.widths = (self.widths + [w])[-15:]
        return left, right


class ChainReader:
    """Krampus Kraken: wraps chains around the bar for about ten seconds, and the bar shrinks to a third.

    The chains run as several parallel diagonals across the bar, the same for every rod. While they are there, the
    edges are measured again in every picture, because the known width and colour do not apply then."""

    def __init__(self, *args):
        self.args = args
        self.on = False
        self.hits = []           # times at which chains were visible
        self.seen = 0.0          # last seen with certainty
        self.last = None         # (t, Reel)
        self.line = None
        self.widths = []         # (t, width) of the last pictures
        self.odd = None          # since when the width no longer fits
        self.wide = []           # widths measured before, the normal width comes from these

    def usual(self, r):
        """Remembers the normal width. True = the bar is as always, then there is nothing to look for."""
        if self.on or r is None or r.left is None:
            return False
        w, known = r.right - r.left, self.normal()
        if len(self.wide) < 40 and 0.01 < r.left and r.right < 0.99:
            self.wide.append(w)
        return bool(known and r.white and abs(w - known) < 0.025)

    def normal(self):
        return float(np.median(self.wide)) if len(self.wide) >= 5 else None

    @staticmethod
    def pattern(img, bar, line):
        """0 = no chains, 1 = weak (dark bar), 2 = clear."""
        c, (a, b) = STRIP_H // 2, bar
        p = img[c - 20:c + 21, a + 3:b - 3].astype(np.float32).mean(2)
        h, w = p.shape
        if w < 60:
            return 0
        p -= cv2.blur(p, (61, 1), borderType=cv2.BORDER_REFLECT)
        free = np.abs(np.arange(w) + a + 3 - line) > 12
        p[:, ~free] = 0
        full = float((p ** 2).mean())
        if full < 25:
            return 0
        rows, cols = np.arange(h)[:, None], np.arange(w)[None]

        def along(shift):
            at = (cols + shift).ravel()
            n = np.bincount(at, np.broadcast_to(free, (h, w)).ravel())
            s = np.bincount(at, p.ravel())
            return s[n > 0.6 * h] / n[n > 0.6 * h]
        up, down = along(rows), along(h - 1 - rows)
        if len(up) < 40 or len(down) < 40:
            return 0
        u, d = float((up ** 2).mean()) / full, float((down ** 2).mean()) / full
        bands = sum(q - o >= 3 for o, q in runs(up < -0.5 * up.std()))
        if u > 0.5 and u > 2.5 * d and full > 900 and bands >= 3:
            return 2
        return int(u > 0.12 and u > 2 * d and bands >= 3)

    def read(self, t, img):
        """Reel while chains are around the bar, otherwise None."""
        n, wide = TRACK_W, self.normal()
        img = Keeper._shape(img)
        rd = AnyReader(*self.args)
        rd.line = self.line if self.on else None
        line = rd._tall_line(img)
        bar = rd._lip_bar(img, line) if line is not None else None
        if bar is not None and rd.contrast < 25:
            bar = None
        kind = self.pattern(img, bar, line) if bar else 0
        if not self.on:
            # A single slash is not a chain: several diagonals, several pictures, and the bar is narrower than usual
            small = bar and wide and (bar[1] - bar[0]) / n < 0.93 * wide
            if not (kind == 2 and (small or not wide) or kind == 1 and small and (bar[1] - bar[0]) / n < 0.7 * wide):
                self.hits = [q for q in self.hits if t - q < 0.15]
                return None
            self.hits = [q for q in self.hits if t - q < 0.4] + [t]
            if len(self.hits) < (3 if kind == 2 else 5) or t - self.hits[0] < 0.03:
                return None
            self.on, self.seen, self.widths, self.odd = True, t, [], None
        if kind:
            self.seen = t
        elif t - self.seen > (0.15 if bar and self.odd else 0.7):
            self.on, self.hits, self.last = False, [], None       # chains gone, the bar grows again
            return None
        if bar is None:
            return self.last[1] if self.last and t - self.last[0] < 0.3 else None
        w = bar[1] - bar[0]
        self.widths = [q for q in self.widths if t - q[0] < 0.4]
        known = float(np.median([q[1] for q in self.widths])) if len(self.widths) >= 5 else None
        steady = known and max(abs(q[1] - known) for q in self.widths) < 0.04 * n
        if steady and abs(w - known) > 0.04 * n:
            self.odd = self.odd or t
            if t - self.odd < 0.1:                                 # something is in front: known width at the best position
                rd.widths, rd.span = [known] * 3, self.last and (self.last[1].left * n, self.last[1].right * n)
                bar = rd._lip_bar(img, line)
            else:
                self.widths = []
        else:
            self.odd = None if known else self.odd
            self.widths.append((t, w))
        self.line = line
        r = Reel(line / n, bar[0] / n, bar[1] / n, False, False, True)
        self.last = t, r
        return r


class InnerReader(AnyReader):
    """Reads reel bars with a fixed frame, where the bar is inside and does not stick out.

    At the start fish and bar are exactly in the middle. From there it looks to the left and right for the place where
    the colour changes. After that the colours of bar, reel bar and fish are known and are followed."""

    def __init__(self, w, h, scale, cy, known=None):
        self.known = known       # (bar, reel bar, fish, width) of this rod
        super().__init__(w, h, scale, cy)

    def fresh(self):
        return InnerReader(*self.args, self.known)

    def reset(self):
        super().reset()
        self.bar = None
        self.grown = []
        if self.known:
            self.bar, self.track, self.ink = (np.array(q, np.float32) for q in self.known[:3])
            self.width = float(self.known[3])

    def read(self, img):
        missing = self.full_h - img.shape[0]
        if missing > 0:
            img = cv2.copyMakeBorder(img, 0, missing, 0, 0, cv2.BORDER_REPLICATE)
        img = resize_to(img, TRACK_W, STRIP_H)
        self.strip = self._frame(img)[0] > (0.72 if self.strip_ok else 0.86)
        # Above and below the middle: arrows and patterns disturb least there
        rows = np.concatenate([self._rows(img, -15, -6), self._rows(img, 7, 16)]).astype(np.float32)
        if not self.strip and self.strip_ok and self.bar is not None:
            tol = min(38.0, max(8.0, 0.45 * float(np.abs(self.bar - self.track).max())))
            self.strip = min((np.abs(rows - q).max(2) < tol).mean() for q in (self.bar, self.track)) > 0.08 and \
                sum((np.abs(rows - q).max(2) < tol).mean() for q in (self.bar, self.track)) > 0.4
        if not self.strip:
            return None
        if self.bar is None and not self._start(img, rows):
            return None
        got = self._follow(rows)
        if got is None:
            return None
        self.strip_ok = True
        n = TRACK_W
        line, left = got
        self.line = line
        if left is None:
            return Reel(line / n, None, None, False)
        self.last_left = left
        self.known = self.bar.tolist(), self.track.tolist(), self.ink.tolist(), float(self.width)
        return Reel(line / n, left / n, (left + self.width) / n, False, False, True)

    def _start(self, img, rows):
        """Learn colours and width while everything is in the middle."""
        n = TRACK_W
        c = n // 2
        col = np.median(rows, 0)
        base = np.median(np.concatenate([col[c - 60:c - 18], col[c + 18:c + 60]]), 0)
        off = np.abs(col - base).max(1)
        lines = [(a, b) for a, b in runs(off[c - 30:c + 31] > 30) if 4 <= b - a <= 26]
        if len(lines) != 1:
            return False
        a, b = lines[0][0] + c - 30, lines[0][1] + c - 30
        if abs((a + b) / 2 - c) > 0.012 * n:
            return False
        ink = np.median(rows[:, (a + b) // 2 - 1:(a + b) // 2 + 2], (0, 1))
        same = off < 18
        same[a - 8:b + 8] = True
        spans = []
        for p, q in runs(same):                 # bridge arrows and patterns in the bar
            if q - p < 8:
                continue
            if spans and p - spans[-1][1] <= 24 and self._alike(col, spans[-1], (p, q)):
                spans[-1][1] = q
            else:
                spans.append([p, q])
        span = next((s for s in spans if s[0] <= c < s[1]), None)
        if span is None:
            return False
        left, right = span
        if abs(left + right - n) > 0.03 * n or not 0.05 * n < right - left < 0.85 * n:
            return False
        out = np.concatenate([col[8:left - 14], col[right + 14:n - 8]])
        if len(out) < 60:
            return False
        track = np.median(out, 0)
        gap = float(np.abs(track - base).max())
        if gap < 20 or (np.abs(out - track).max(1) < 0.5 * gap).mean() < 0.75 or np.abs(ink - track).max() < 20:
            return False
        if (off[left:right] < 18).mean() < 0.7 or self._lips(img, left, right) > 25:
            return False
        self.bar, self.track, self.ink, self.width = base, track, ink, float(right - left)
        self.line, self.last_left = (a + b) / 2, float(left)
        return True

    @staticmethod
    def _alike(col, p, q):
        return np.abs(np.median(col[p[0]:p[1]], 0) - np.median(col[q[0]:q[1]], 0)).max() < 14

    def _lips(self, img, left, right):
        """How clearly the bar sticks out of the reel bar. Then it is a usual reel bar and not a frame."""
        seen = []
        for a, b in ((-27, -23), (23, 28)):
            col = self._rows(img, a, b).astype(np.float32).mean(0)
            for x, k in ((left, 1), (right, -1)):
                p, q = (col[min(x + k * u, x + k * v):max(x + k * u, x + k * v)].mean(0) for u, v in ((5, 17), (-17, -5)))
                seen.append(float(np.abs(p - q).max()))
        return min(seen)

    def _follow(self, rows):
        n = TRACK_W
        gap = float(np.abs(self.bar - self.track).max())
        tol = min(38.0, max(8.0, 0.45 * gap))
        near = lambda color, d: (np.abs(rows - color).max(2) < d).mean(0)
        b, t, ink = near(self.bar, tol), near(self.track, tol), near(self.ink, 26)
        k = cv2.blur(ink[None], (7, 1), borderType=cv2.BORDER_REPLICATE)[0]
        pad = np.pad(k, 16, mode="edge")
        clear = k - np.maximum(pad[:n], pad[32:])
        score = clear.copy()
        if self.line is not None:
            score -= 0.8 * np.minimum(np.abs(np.arange(n) - self.line) / n, 0.3)
        i = int(np.argmax(score))
        if k[i] < 0.45 or clear[i] < 0.3:
            return None
        p, q = max(0, i - 9), min(n, i + 10)
        w = np.clip(k[p:q] - 0.4 * k[i], 0, None)
        line = float((np.arange(p, q) * w).sum() / w.sum())
        # Bar: the window of the known width that contains the most bar and the least reel bar
        d = 1.3 * b - 0.7 * t - 0.3
        lo, hi = max(0, round(line) - 14), min(n, round(line) + 15)
        d[lo:hi] = 0
        cs = np.concatenate([[0], np.cumsum(d)])
        size = min(n - 1, round(self.width))
        pos = np.arange(0, n - size + 1)
        fit = 2 * (cs[pos + size] - cs[pos]) - cs[-1]
        if self.last_left is not None:
            fit = fit - 0.25 * np.abs(pos - self.last_left)
        left = int(pos[np.argmax(fit)])
        ins = np.ones(n, bool)
        ins[lo:hi] = False
        out = ins.copy()
        ins[:left] = ins[left + size:] = False
        out[left:left + size] = False
        if ins.sum() < 20 or b[ins].mean() < 0.4 or out.sum() > 40 and t[out].mean() < 0.35:
            return line, None
        self._grow(b, t, left, size, lo, hi)
        good = np.abs(rows[:, ins] - self.bar).max(2) < tol             # the colour may change slowly
        self.bar = self.bar + 0.05 * (rows[:, ins][good].mean(0) - self.bar)
        return line, float(left)

    def _grow(self, b, t, left, size, lo, hi):
        """Has the bar really become wider or narrower?"""
        n = len(b)
        m = b > 0.5
        m[lo:hi] = True
        m = cv2.morphologyEx(m.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8))[0]
        best = max(runs(m > 0), key=lambda r: r[1] - r[0], default=(0, 0))
        w = best[1] - best[0]
        if best[0] < 8 or best[1] > n - 8 or lo - 8 < best[0] < hi + 8 or lo - 8 < best[1] < hi + 8 or abs(w - size) < 10:
            self.grown = self.grown[1:]
            return
        self.grown.append(w)
        if len(self.grown) >= 12:
            if max(self.grown) - min(self.grown) < 0.03 * n and 0.05 * n < w < 0.9 * n:
                self.width = float(np.median(self.grown))
            self.grown = []


class Keeper:
    """Keeps bar and fish when something is in front: slashes, flashes, sparks of any size and colour.

    Learns colours and bar width of the rod in clean pictures. If a measurement does not fit the pictures before it,
    only the spots that are not covered are measured. If everything is covered, the last movement continues for a
    moment."""
    HOLD = 0.6               # everything may be covered for this long

    def __init__(self, inner=False):
        self.inner = inner       # reel bar in a frame: only measure inside and beside the middle
        self.tall = 14 if inner else 36
        self.good = 0            # clean pictures so far
        self.width = None
        self.bar = self.track = self.ink = None      # colours: bar, reel bar, fish
        self.solid = False       # bar in one colour?
        self.lines = []          # last measurements (t, fish) in pixels
        self.lefts = []          # last measurements (t, left edge of the bar)
        self.odd = []            # measurements that do not fit
        self.real = True         # last answer measured (not just extrapolated)?
        self.saved = 0           # how often it helped

    def fix(self, t, img, r):
        """Check measurement r and replace it if necessary. None = no reel bar any more."""
        n = TRACK_W
        self.real = True
        full = r is not None and r.left is not None
        if self.good < 4:
            if full and self._clean(img, r):
                self._learn(img, r)
                self._add(t, r.line * n, r.left * n)
            return r
        img = self._shape(img)
        line, reach_l = self._guess(self.lines, t, 900, TRACK_W - 1)
        left, reach_b = self._guess(self.lefts, t, 1600, max(0, TRACK_W - self.width))
        same_w = full and abs((r.right - r.left) * n - self.width) < 0.02 * n
        fits = same_w and abs(r.line * n - line) < reach_l and abs(r.left * n - left) < reach_b
        if fits and self._clean(img, r):
            self.odd.clear()
            self._add(t, r.line * n, r.left * n)
            self._learn(img, r)
            return r
        a, x = self._bar_at(img, left, reach_b), self._line_at(img, line, reach_l)
        if full:
            # Only believe what the picture supports better than the own measurement
            if same_w and (a is None or self._bar_proof(img, r.left * n) > self._bar_proof(img, a) + 0.05
                           or abs(r.left * n - a) < 6) and (a is not None or abs(r.left * n - left) < reach_b):
                a = r.left * n
            if x is None and abs(r.line * n - line) < reach_l or x is not None and (
                    abs(r.line * n - x) < 6 or self._line_proof(img, r.line * n) > self._line_proof(img, x) + 0.1):
                x = r.line * n
            if a == r.left * n and x == r.line * n:
                self.odd.clear()
                self._add(t, x, a)
                return r
            # If a different measurement stays stable for long, it is right: the bar has grown, for example
            now = (t, r.line, r.left, r.right)
            if self.odd and max(abs(p - q) for p, q in zip(now[1:], self.odd[-1][1:])) > 0.05:
                self.odd.clear()
            self.odd.append(now)
            if len(self.odd) >= 4 and t - self.odd[0][0] > (0.5 if a is not None and x is not None else 0.25):
                self.__init__(self.inner)
                return r
        if a is None and x is None:
            if t - max(self.lines[-1][0], self.lefts[-1][0]) > self.HOLD or not self._still(img, left):
                return r
            self.real = False
        self._add(t, x, a)
        self.saved += 1
        if x is None and t - self.lines[-1][0] > 1.0:
            return r
        x = line if x is None else x
        if a is None and t - self.lefts[-1][0] > self.HOLD:
            return r if full else Reel(x / n, None, None, False)
        a = left if a is None else a
        return Reel(x / n, a / n, (a + self.width) / n, False, False, r is not None and r.styled)

    @staticmethod
    def _shape(img):
        if img.shape[0] < STRIP_H * img.shape[1] / TRACK_W - 2:
            miss = round(STRIP_H * img.shape[1] / TRACK_W) - img.shape[0]
            img = cv2.copyMakeBorder(img, 0, miss, 0, 0, cv2.BORDER_REPLICATE)
        return resize_to(img, TRACK_W, STRIP_H)

    def _add(self, t, line, left):
        for name, v in (("lines", line), ("lefts", left)):
            if v is not None:
                setattr(self, name, [p for p in getattr(self, name) if t - p[0] < 0.25][-7:] + [(t, float(v))])

    @staticmethod
    def _guess(seen, t, fastest, top):
        """(where it should be now, how far off it may be)"""
        t1, v = seen[-1]
        dt, gap = t1 - seen[0][0], t - t1
        if dt > 0.05:
            v += float(np.clip((v - seen[0][1]) / dt, -fastest, fastest)) * min(gap, 0.12) * 0.8
        return float(np.clip(v, 0, top)), (0.045 + 0.9 * min(0.7, gap)) * TRACK_W

    def _body(self, img):
        c = STRIP_H // 2
        if self.inner:
            return np.concatenate([img[c - 15:c - 6], img[c + 7:c + 16]]).astype(np.float32)
        return img[c - 17:c + 18].astype(np.float32)

    def _parts(self, img, r):
        c = STRIP_H // 2
        a, b, x = (round(v * TRACK_W) for v in (r.left, r.right, r.line))
        cols = np.arange(TRACK_W)
        free = np.abs(cols - x) > 14
        return self._body(img), free & (cols > a + 6) & (cols < b - 6), free & ((cols < a - 8) | (cols > b + 8)), x, c

    def _clean(self, img, r):
        """Is nothing in front of the reel bar right now? Then the reel bar beside the bar is the same everywhere."""
        img = self._shape(img)
        body, _, out, x, c = self._parts(img, r)
        if not 3 < x < TRACK_W - 4 or r.right - r.left < 0.05:
            return False
        ink = img[c - self.tall + 2:c + self.tall - 1, x - 1:x + 2].astype(np.float32).mean(1)
        if np.abs(ink - np.median(ink, 0)).max(1).mean() > 14:
            return False
        if out.sum() < 30:
            return self.good > 0
        p = body[:, out]
        return float((np.abs(p - np.median(p, (0, 1))).max(2) > 30).mean()) < 0.12

    def _learn(self, img, r):
        img = self._shape(img)
        body, ins, out, x, c = self._parts(img, r)
        k = 1.0 if not self.good else 0.25

        def mix(old, new):
            return new if old is None else old + k * (new - old)
        w = (r.right - r.left) * TRACK_W
        self.width = mix(self.width, w)
        p = body[:, ins]
        bar = np.median(p, (0, 1))
        self.solid = float((np.abs(p - bar).max(2) > 40).mean()) < 0.25
        self.bar = bar if not self.solid else mix(self.bar, bar)
        if out.sum() >= 30:
            self.track = mix(self.track, np.median(body[:, out], (0, 1)))
        self.ink = mix(self.ink, np.median(img[c - self.tall + 2:c + self.tall - 1, x - 1:x + 2].astype(np.float32), (0, 1)))
        self.good += 1

    def _share(self, img):
        """For each column the share in bar colour and in reel bar colour. Covered parts count for neither."""
        body = self._body(img)
        tol = float(np.clip(0.45 * np.abs(self.bar - self.track).max(), 8, 38))
        t = (np.abs(body - self.track).max(2) < tol).mean(0)
        return (np.abs(body - self.bar).max(2) < tol).mean(0) if self.solid else 1 - t, t

    def _bar_proof(self, img, left):
        """-1..1: how well bar and reel bar fit this position."""
        if self.track is None:
            return 0.0
        b, t = self._share(img)
        a = max(0, round(left))
        d = b - t
        return float((2 * d[a:a + round(self.width)].sum() - d.sum()) / len(d))

    def _line_proof(self, img, x):
        """0..1: how much of the fish marker is visible at this spot."""
        c, x = STRIP_H // 2, round(x)
        q = img[c - self.tall:c + self.tall + 1, max(0, x - 2):x + 3].astype(np.float32)
        return float((np.abs(q - self.ink).max(2) < 26).mean()) if q.size else 0.0

    def _bar_at(self, img, guess, reach):
        if self.track is None:
            return None
        n, w = TRACK_W, round(self.width)
        b, t = self._share(img)
        cs = np.concatenate([[0], np.cumsum(b - t)])
        a = np.arange(max(0, int(guess - reach)), min(n - w, int(guess + reach) + 1) + 1)
        if not len(a):
            return None
        inside = cs[a + w] - cs[a]
        i = int(np.argmax(2 * inside - cs[-1] - 0.25 * np.abs(a - guess)))
        left = int(a[i])
        # The change must really be visible at one edge at least
        k = 14

        def edge(x, sign):
            if x < k or x > n - k:
                return False
            return sign * (b[x:x + k].mean() - b[x - k:x].mean()) > 0.45 and sign * (t[x - k:x].mean() - t[x:x + k].mean()) > 0.45
        if not edge(left, 1) and not edge(left + w, -1):
            return None
        return float(left)

    def _line_at(self, img, guess, reach):
        c, n = STRIP_H // 2, TRACK_W
        x0, x1 = max(0, int(guess - reach) - 20), min(n, int(guess + reach) + 21)
        rows = img[c - self.tall:c + self.tall + 1, x0:x1].astype(np.float32)
        hit = (np.abs(rows - self.ink).max(2) < 26).mean(0)
        if len(hit) < 45:
            return None
        k = cv2.blur(hit[None], (9, 1), borderType=cv2.BORDER_REPLICATE)[0]
        pad = np.pad(k, 13, mode="edge")
        side = np.maximum(pad[:-26], pad[26:])            # a wide area in the fish marker's colour does not count
        cols = np.arange(x0, x1)
        score = k - side - 0.002 * np.abs(cols - guess)
        i = int(np.argmax(score))
        if k[i] < 0.3 or k[i] - side[i] < 0.22 or abs(cols[i] - guess) > reach:
            return None
        a, b = max(0, i - 7), min(len(k), i + 8)
        q = np.clip(k[a:b] - 0.5 * k[i], 0, None)
        return float((cols[a:b] * q).sum() / q.sum())

    def _still(self, img, left):
        """Is anything of bar and reel bar still visible behind what covers it?"""
        if self.track is None:
            return False
        b, t = self._share(img)
        a = max(0, round(left))
        ins = np.zeros(TRACK_W, bool)
        ins[a:a + round(self.width)] = True
        return b[ins].mean() > 0.2 and ((~ins).sum() < 40 or t[~ins].mean() > 0.2)


def white_row(img, scale):
    """Middle of the white bar in an area (pixels from the top) or None. The bar is a white block of known height; text,
    snow and the thin progress display have other heights."""
    part = is_white(img).mean(1)
    high = BAR_H * scale
    best = None
    for a, b in runs(part > 0.12):
        if 0.8 * high < b - a < 1.2 * high and (best is None or part[a:b].mean() > best[0]):
            best = part[a:b].mean(), (a + b - 1) / 2
    return best and float(best[1])


def progress(img):
    """Level of the white progress display below the reel bar (0..1) or None when it is not clearly visible."""
    white = is_white(img, 200, 30).mean(0) > 0.5
    n = len(white)
    edge = int(np.argmin(np.concatenate([[0], np.cumsum(np.where(white, -1, 1))])))
    if edge > 0 and white[:edge].mean() < 0.9 or edge < n and white[edge:].mean() > 0.1:
        return None
    if edge < n and float(img[:, edge:].mean()) > 110:
        return None                              # the dark display must be beside it, otherwise it is only background
    return edge / n


def locate_any(img):
    """Look for a reel bar in any colour. It is at almost the same height at all window sizes."""
    h, w = img.shape[:2]
    best = None
    for s in guess_scales(w, h, 0.03):
        for cy in np.arange(0.848 * h, 0.866 * h, 4 * s):
            rd = AnyReader(w, h, s, float(cy))
            a, b, c, d = rd.box
            if d - b < 90 * s:
                continue
            crop = img[b:d, a:c]
            part, off = rd._frame(resize_to(crop, TRACK_W, STRIP_H)) if d - b == rd.full_h else (0, 0)
            if part < 0.88:
                continue
            # The reel bar ends exactly here on the right and left: that reveals the scale
            y0, y1 = round(cy + (off - 14) * s), round(cy + (off + 15) * s)
            g = round(5 * s) + 2
            ends = []
            for x, k in ((a, 1), (c, -1)):
                p = img[y0:y1, min(x + k, x + k * g):max(x + k, x + k * g)].astype(np.float32).mean((0, 1))
                q = img[y0:y1, min(x - k * 2, x - k * g * 2):max(x - k * 2, x - k * g * 2)].astype(np.float32).mean((0, 1))
                ends.append(float(np.abs(p - q).max()))
            score = part + min(min(ends), 40) / 100
            if min(ends) > 8 and (best is None or score > best[0]):
                best = score, s, float(cy + off * s)
    if best is None:
        return None
    # Hit the height exactly: take the middle of the range in which the bar can be read
    _, s, cy = best
    framed = []
    for k in np.arange(-6, 6.1, 1) * s:
        rd = InnerReader(w, h, s, cy + k)
        a, b, c, d = rd.box
        if rd.read(img[b:d, a:c]) is not None:
            framed.append(cy + k)
    if framed:
        return s, float(np.median(framed))
    good = []
    for k in np.arange(-6, 6.1, 1) * s:
        rd = AnyReader(w, h, s, cy + k)
        a, b, c, d = rd.box
        r = rd.read(img[b:d, a:c])
        if r is not None and r.left is not None and rd.contrast > 7:
            good.append((round(rd.contrast), cy + k))
    if not good:
        return None
    top = max(g[0] for g in good)
    return s, float(np.median([g[1] for g in good if g[0] >= 0.8 * top]))


def locate_reel(img):
    """Looks for the reel bar without prior knowledge (new resolution). At the start the white bar is exactly in the
    middle of the window. Returns (scale, y) or None."""
    h, w = img.shape[:2]
    top = round(h * 0.55)
    x0 = round(w * 0.15)
    m = is_white(img[top:, x0:w - x0]).astype(np.uint8)
    gap = max(15, round(h * 0.013)) | 1       # the fish marker splits the bar
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    for x, y, bw, bh, area in sorted(st[1:].tolist(), key=lambda q: -q[4]):
        if not 0.015 * h < bh < 0.09 * h:
            continue
        if not bh < bw < 19.6 * bh or area < 0.85 * bw * bh:
            continue
        if abs(x0 + x + bw / 2 - w / 2) > 0.015 * w:
            continue
        scale = bh / BAR_H
        near = min(guess_scales(w, h), key=lambda g: abs(g / scale - 1))
        if abs(near / scale - 1) < 0.05:     # more exact than the pixel measurement
            scale = near
        cy = top + y + bh / 2
        rd = ReelReader(w, h, scale, cy)
        a, b, c, d = rd.box
        r = rd.read(img[b:d, a:c])
        if r and r.sure and abs(r.line - 0.5) < 0.04:
            return scale, cy
    return None


def locate_styled(img):
    """Like locate_reel, but for rods without a white bar: the fish marker always has the same colour and is exactly in
    the middle at the start."""
    h, w = img.shape[:2]
    top, x0 = round(h * 0.78), round(w * 0.48)
    c = img[top:round(h * 0.94), x0:w - x0].astype(np.int16)
    m = (np.abs(c - LINE_BGR).max(2) < 24).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    for x, y, bw, bh, area in st[1:].tolist():
        if bh < 20 or area < 0.55 * bw * bh:
            continue
        cy = top + y + bh / 2
        # In all recordings the reel bar follows the width of the window.
        # At 16:9 the height is only 4 % off, so the width comes first.
        for s in sorted(guess_scales(w, h), key=lambda g: abs(g - w / REF_W)):
            if abs(bh / (82 * s) - 1) > 0.12 or not 4 * s <= bw <= 20 * s:
                continue
            rd = ReelReader(w, h, s, cy)
            a, b, c2, d = rd.box
            r = rd.read(img[b:d, a:c2])
            if r and r.styled:
                return s, cy
    return None


def runs(mask):
    """[(start, end)] of all connected True ranges."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


class ShakeFinder:
    """Looks for the SHAKE button.
    Text = button is there.
    Ring = blue marker of the UI navigation: it is on, Enter works."""
    H = 480          # picture height for the ring search
    TH = 688         # picture height for the text search

    def __init__(self):
        self.scales = {}     # window size -> confirmed scale
        self.turn = 0
        self.missed = 0      # looks without a match since the scale is known
        self.score = 0.0
        self.spot = None     # middle of the last text found
        self.size = 1.0      # and its scale
        self.quick = False   # Speed mode: search roughly first, then exactly only at the best spots
        self.kernels = []
        for r in np.arange(23.0, 29.1, 1.0):  # outer radius at a height of 480 px
            n = 31
            y, x = np.mgrid[-n:n + 1, -n:n + 1]
            d = np.hypot(x, y)
            ring = ((d < r - 0.4) & (d > r - 2.4)).astype(np.float32)
            disc = (d < r - 5).astype(np.float32)
            self.kernels.append(ring / ring.sum() - disc / disc.sum())
        text = load_asset("shake.png", cv2.IMREAD_COLOR)
        f = self.TH / REF_H
        self.texts = [self._thin(cv2.resize(text, None, fx=f * k, fy=f * k,
                                            interpolation=cv2.INTER_AREA))
                      for k in (0.86, 0.93, 1.0)]
        self.small = [self._thin(cv2.resize(text, None, fx=f * k / 2, fy=f * k / 2,
                                            interpolation=cv2.INTER_AREA), 3)
                      for k in (0.86, 0.93, 1.0)]

    @staticmethod
    def _thin(img, n=5):
        """Keep only thin bright strokes, remove the background."""
        g = cv2.min(cv2.min(img[..., 0], img[..., 1]), img[..., 2])
        return cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((n, n), np.uint8))

    def state(self, img):
        """0 = no SHAKE, 1 = button without marker, 2 = with blue marker"""
        h, w = img.shape[:2]
        known = self.scales.get((w, h))
        self.turn += 1
        if known:
            got = self._state(img, known) or self._state(img, known * 1.1)      # the button pulses
            if got or (w, h) in KNOWN or self.turn % 8:
                self.missed = 0 if got else self.missed + 1
                return got
            if self.missed < 40:
                return 0
            # nothing for long: maybe the remembered scale is wrong
        guesses = SHAKES.get((w, h)) or guess_scales(w, h, 0.04)
        got = [(self._state(img, s), self.score, s, self.spot) for s in guesses]
        hit = max(got, key=lambda g: g[:2])
        if hit[0]:
            self.spot, self.size = hit[3], hit[2]
            self._measure(img, hit[2])
            return hit[0]
        if (w, h) in KNOWN:
            return 0
        # Unknown size: try further scales in turn, but more strictly
        extra = [guesses[0] * f for f in (0.83, 1.2, 0.69, 1.44, 0.58, 1.73)]
        s = extra[self.turn % len(extra)]
        if self.find_text(img, s)[2] < 0.62 or not self._measure(img, s):
            return 0
        return self._state(img, self.scales[(w, h)])

    def _measure(self, img, near):
        """Find the exact scale of the text and remember it. It does not shrink at the same rate as the window."""
        tries = [near * k for k in (0.84, 0.88, 0.92, 0.96, 1, 1.04, 1.08, 1.12)]
        score, s = max((self.find_text(img, q, full=True)[2], q) for q in tries)
        if score < 0.75:
            return False
        self.scales[(img.shape[1], img.shape[0])] = s
        self.missed = 0
        return True

    def _state(self, img, s):
        """A blue ring alone never counts (water, night light): it must be around the text. That also saves searching the
        whole picture."""
        spots = self._text_spots(img, s)
        self.score = spots[0][2] if spots else 0.0
        state = 0
        for x, y, score in spots:
            if not state:
                self.spot, self.size = (x, y), s
            if score >= 0.6:
                # Behind the caught fish the ring is only pale
                if self._ring_at(img, s, x, y) >= 0.3:
                    self.spot = x, y
                    return 2
                state = 1
            elif self._ring_at(img, s, x, y) >= 0.72:
                self.spot = x, y
                return 2
        return state

    def _ring_at(self, img, scale, x, y):
        d = 120 * scale
        x0, y0 = max(0, int(x - d)), max(0, int(y - d))
        return self.find_ring(img[y0:int(y + d), x0:int(x + d)], scale, (x - x0, y - y0))[2]

    def _text_spots(self, img, scale, count=8):
        """The best spots [(x, y, score)] from 0.4 on, best first."""
        if self.quick:
            return self._quick_spots(img, scale, count)
        f = self.TH / REF_H / scale
        h, w = img.shape[:2]
        x0, y0 = round(w * 0.08), round(h * 0.03)      # a SHAKE never appears at the edge
        sm = self._thin(cv2.resize(img[y0:h - y0, x0:w - x0], None, fx=f, fy=f,
                                   interpolation=cv2.INTER_AREA))
        out = []
        for t in self.texts:
            th, tw = t.shape
            m = cv2.matchTemplate(sm, t, cv2.TM_CCOEFF_NORMED)
            for _ in range(count):
                _, mx, _, (cx, cy) = cv2.minMaxLoc(m)
                if mx < 0.4:
                    break
                out.append((x0 + (cx + tw / 2) / f, y0 + (cy + th / 2) / f, mx))
                m[max(0, cy - th // 2):cy + th // 2 + 1, max(0, cx - tw // 2):cx + tw // 2 + 1] = 0
        return sorted(out, key=lambda p: -p[2])[:count]

    def _quick_spots(self, img, scale, count):
        """Like _text_spots, but first in the half-size picture and exactly only where something can be."""
        f = self.TH / REF_H / scale
        h, w = img.shape[:2]
        x0, y0 = round(w * 0.08), round(h * 0.03)
        sm = self._thin(cv2.resize(img[y0:h - y0, x0:w - x0], None, fx=f / 2, fy=f / 2,
                                   interpolation=cv2.INTER_AREA), 3)
        rough = []
        for t in self.small:
            th, tw = t.shape
            m = cv2.matchTemplate(sm, t, cv2.TM_CCOEFF_NORMED)
            for _ in range(5):
                _, mx, _, (cx, cy) = cv2.minMaxLoc(m)
                if mx < 0.3:
                    break
                x, y = x0 + (cx + tw / 2) * 2 / f, y0 + (cy + th / 2) * 2 / f
                if all(abs(x - q[0]) > 8 / f or abs(y - q[1]) > 8 / f for q in rough):
                    rough.append((x, y))
                m[max(0, cy - th // 2):cy + th // 2 + 1, max(0, cx - tw // 2):cx + tw // 2 + 1] = 0
        th, tw = self.texts[-1].shape
        dx, dy = (tw / 2 + 12) / f, (th / 2 + 12) / f
        out = []
        for x, y in rough:
            a, b = max(0, int(x - dx)), max(0, int(y - dy))
            part = img[b:int(y + dy) + 1, a:int(x + dx) + 1]
            if min(part.shape[0] * f - th, part.shape[1] * f - tw) < 1:
                continue
            u, v, score = self.find_text(part, scale)
            if score >= 0.4:
                out.append((a + u, b + v, score))
        return sorted(out, key=lambda p: -p[2])[:count]

    def find_text(self, img, scale, full=False):
        """(x, y, score) of the best SHAKE text."""
        f = self.TH / REF_H / scale
        sm = self._thin(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        best = (0, 0, 0)
        for t in self.texts[-1:] if full else self.texts:   # full: only full size
            _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(sm, t, cv2.TM_CCOEFF_NORMED))
            if mx > best[2]:
                best = ((loc[0] + t.shape[1] / 2) / f, (loc[1] + t.shape[0] / 2) / f, mx)
        return best

    def find_ring(self, img, scale, near=None):
        """(x, y, score) of the best blue ring, optionally only around near=(x, y)."""
        f = self.H / REF_H / scale
        sm = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.int16)
        b, g, r = sm[..., 0], sm[..., 1], sm[..., 2]
        mask = ((b > 110) & (b - r > 50) & (g > 75) & (g > r)).astype(np.float32)
        best = (0, 0, 0)
        if mask.sum() < 80:
            return best
        for k in self.kernels:
            v = cv2.filter2D(mask, cv2.CV_32F, k, borderType=cv2.BORDER_CONSTANT)
            ox = oy = 0
            if near:
                ox, oy = max(0, round(near[0] * f) - 5), max(0, round(near[1] * f) - 5)
                v = v[oy:oy + 11, ox:ox + 11]
            _, mx, _, loc = cv2.minMaxLoc(v)
            if mx > best[2]:
                best = ((loc[0] + ox) / f, (loc[1] + oy) / f, mx)
        return best


def load_asset(name, mode):
    raw = np.fromfile(str(Path(__file__).parent / name), np.uint8)
    return cv2.imdecode(raw, mode)


DIGITS = np.hsplit(load_asset("digits.png", cv2.IMREAD_GRAYSCALE), 5)   # 1 to 5


def selected_slot(img):
    """Hotbar slot in the hand. If Windows is set to more than 100 %, the hotbar can be larger: then the digit has to be
        readable too."""
    found = _slot(img)
    if found:
        return found
    found = _slot(img, 1.7)
    return found if found and found[0] else None


def _slot(img, zoom=1.0):
    """Hotbar slot with a white border = item in hand. Returns (slot number or None, x, y, size), None = nothing in hand.
    """
    h, w = img.shape[:2]
    f = min(h / REF_H, w / REF_W)
    top, x0 = max(0, h - round(130 * zoom * max(h / REF_H, 0.85))), round(w * 0.2)
    m = (img[top:, x0:w - x0].min(2) > 195).astype(np.uint8)
    # The hotbar usually has a fixed 68 px, no matter how large the window is
    lo, hi = round(45 * min(f, 1)) | 1, round(100 * zoom * max(h / REF_H, w / REF_W, 0.85))
    tall = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((lo, 1), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(tall, connectivity=8)
    sides = [q for q in st[1:].tolist() if q[2] <= max(3, 5 * f) * zoom and q[3] <= hi]
    found = _framed_slot(img, m, sides, sides, x0, top, lo, hi)
    if found or m.mean() < 0.12:
        return found
    # Bright floor (snow): the white frame disappears in it. Then the edges towards the dark slot count.
    pairs = []
    for step in (-1, 1):
        edge = m & (1 - np.roll(m, step, 1))
        tall = cv2.morphologyEx(edge, cv2.MORPH_OPEN, np.ones((lo, 1), np.uint8))
        st = cv2.connectedComponentsWithStats(tall, connectivity=8)[2]
        pairs.append([q for q in st[1:].tolist() if q[2] <= 3 and q[3] <= hi])
    return _framed_slot(img, m, *pairs, x0, top, lo, hi, True)


def _framed_slot(img, m, lefts, rights, x0, top, lo, hi, bright=False):
    for a in lefts:
        for b in rights:
            d = b[0] - a[0]
            if not lo <= d <= hi or abs(a[1] - b[1]) > 2 or abs(a[3] - b[3]) > 3:
                continue
            if abs(d - a[3]) > 0.08 * d + 2:              # must be square
                continue
            y0, y1 = a[1], a[1] + a[3] - 1
            l, r = a[0] + a[2], b[0]
            upper = m[max(0, y0 - 1):y0 + 3, l:r].max(0).mean()
            lower = m[y1 - 2:y1 + 2, l:r].max(0).mean()
            if min(upper, lower) < 0.85 or m[y0 + 4:y1 - 3, l + 2:r - 2].mean() > 0.4:
                continue
            if bright:
                # Slots that are not selected have a black border, the selected one a white one
                q = img[top + y0:top + y1 + 1, x0 + l:x0 + r].min(2).astype(np.float32)
                rim = np.median(np.concatenate([q[4:-4, 0], q[4:-4, -1]]))
                deep = np.median(np.concatenate([q[4:-4, 3:6].ravel(), q[4:-4, -6:-3].ravel()]))
                if rim < 0.7 * deep:
                    continue
            u = d / 67
            px, py = x0 + a[0] + round(2 * u), top + y0 + round(1 * u)
            size = max(8, round(18 * u))
            corner = cv2.resize(img[py:py + size, px:px + size].min(2), (18, 18))
            scores = [cv2.matchTemplate(corner, t, cv2.TM_CCOEFF_NORMED).max() for t in DIGITS]
            k = int(np.argmax(scores))
            return k + 1 if scores[k] > 0.6 else None, x0 + a[0], top + y0, d
    return None


class CastMeter:
    """Reads the vertical cast meter while casting (0..1)."""
    REACH = 90             # how far to the left and right of the last spot is searched first
    FULL = 295             # height of the whole meter if the cap is not detected

    def __init__(self, w, h):
        self.s = 1.0
        f = self.f = h / REF_H      # the 3D view follows the window height
        self.box = (max(0, round(w / 2 - 256 * f)), round(h * 0.22),
                    min(w, round(w / 2 + 461 * f)), round(h * 0.80))
        self.size = (round((self.box[2] - self.box[0]) / f),
                     round((self.box[3] - self.box[1]) / f))
        self.before = None
        self.looks, self.tracks, self.darks, self.certain = 0, [], [], False
        self.last = 0.0        # when the real meter was last visible
        self.place = None      # (middle, lower edge, height) of the meter in the search area, units
        self.spot = None       # spot of the last clear meter
        self.full = self.FULL

    def prepare(self, img):
        """Picture before the click: what is already white there is not the meter."""
        img = resize_to(img, *self.size)
        self.before = self._bars(img)
        self.light = img.min(2).astype(np.int16)
        self.darks = []        # dark spots in front of a bright floor: [middle, upper edge, full height]
        self.tracks = []
        self.looks = 0
        self.certain = False   # recognised by the black frame

    def _bars(self, img):
        """Only vertical white bars; light reflections in the water drop out."""
        m = is_white(img, 185, 45).astype(np.uint8)
        k = np.ones((max(5, round(22 * self.s)), max(2, round(5 * self.s))), np.uint8)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    def read(self, img):
        """Level of the largest meter in the picture, without following it."""
        spots = self._spots(resize_to(img, *self.size))
        if not spots:
            return None
        _, _, h, p, _ = max(spots, key=lambda q: (q[4], q[2]))
        return p

    def _spots(self, img):
        """Everything that can be a meter: (middle, lower edge, height, level, read from the empty part)"""
        out = self._empty_part(img)
        st = cv2.connectedComponentsWithStats(self._bars(img), connectivity=4)[2]
        for x, y, w, h, a in st[1:]:
            if 5 * self.s <= w <= 24 * self.s and h >= 1.5 * w and a > 0.85 * w * h:
                if self.before[y:y + h, x:x + w].mean() > 0.5:
                    continue      # was there before the click
                out.append((x + w / 2, y + h, h, self._fill(img, x, y, w, h), False))
        return out

    def strip(self):
        """Narrow area where the meter was at the last cast, or None. That is much faster."""
        if self.spot is None:
            return None
        x0, y0, x1, y1 = self.box
        a, b = max(0, round((self.spot - self.REACH) * self.f)), min(x1 - x0, round((self.spot + self.REACH) * self.f))
        return (x0 + a, y0, x0 + b, y1) if b - a > 40 else None

    def follow(self, img, t, narrow=False):
        """t = seconds since the click. Returns [(time, level), ...] of the real meter or None. Only what grows evenly at
        the same spot is real. Snow and glowing rods do not do that."""
        self.looks += 1
        spots = []
        if narrow:                        # img is only the area from strip()
            x0 = max(0, round((self.spot - self.REACH) * self.f))
            spots = [(q[0] + x0 / self.f, *q[1:]) for q in self._framed(img)]
        elif self.certain:                  # found: only look there from now on, much faster
            x0 = max(0, round((self.spot - self.REACH) * self.f))
            spots = [(q[0] + x0 / self.f, *q[1:]) for q in self._framed(img[:, x0:round((self.spot + self.REACH) * self.f)])]
        for x, y, tall, p, dark in spots or ([] if narrow else self._framed(img) + self._spots(resize_to(img, *self.size))):
            if p > 2.3 * t + 0.02:
                continue              # it cannot be that full yet: it needs about half a second to the top
            near = [q for q in self.tracks if q["dark"] == dark and max(abs(q["at"][0] - x), abs(q["at"][1] - y)) < 14
                    and (q["ok"] or dark == 2 or p > q["all"][-1][1] - 0.02)]
            if near:
                q = max(near, key=lambda q: len(q["all"]))
            else:
                q = {"all": [], "dark": dark, "ok": False, "from": self.looks, "in": set()}
                self.tracks.append(q)
            q["at"], q["tall"], q["seen"] = (x, y), tall, t
            q["in"].add(self.looks)
            if not q["all"] or abs(p - q["all"][-1][1]) > 0.002:      # only new game frames
                q["all"].append((t, p))
            if dark == 2:                  # the black frame is unmistakable, a small movement is enough
                q["ok"] = q["ok"] or abs(p - q["all"][0][1]) > 0.03
            elif not q["ok"] and len(q["all"]) >= 3:
                (t0, p0), (t1, p1) = q["all"][0], q["all"][-1]
                rate = (p1 - p0) / max(1e-3, t1 - t0)
                even = max(abs(p0 + rate * (u - t0) - v) for u, v in q["all"])
                often = len(q["in"]) / (self.looks - q["from"] + 1)       # flashes of light are not there in every picture
                q["ok"] = often > 0.75 and t1 - t0 > 0.075 and p1 - p0 > 0.09 and 0.25 < rate < 4 and even < 0.08
        self.tracks = [q for q in self.tracks if q["ok"] or t - q["seen"] < 0.15 and len(q["all"]) < 24]
        good = [q for q in self.tracks if q["ok"]]
        if not good:
            return None
        best = max(good, key=lambda q: (t - q["seen"] < 0.1, q["dark"], len(q["all"])))
        self.last = best["seen"]
        self.place = *best["at"], best["tall"]
        self.certain = best["dark"] == 2
        if self.certain:
            self.spot = best["at"][0]
        return best["all"]

    def _framed(self, img):
        """The meter has a black line on the left and right, at every camera distance. The filling is darker on the left
        than on the right, the empty part is not. So it is unmistakable even in front of snow and beside glowing rods.
        """
        k = self.f * REF_H / 1080
        v = img.max(2).astype(np.int16)
        o = 2 if k < 1.5 else 3
        near = np.maximum(np.roll(v, o, 1), np.roll(v, -o, 1))
        m = ((v < 45) & (near > v + 22)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((round(16 * k), 1), np.uint8))    # text in front
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(20, round(60 * k)), 1), np.uint8))
        st = cv2.connectedComponentsWithStats(m, connectivity=4)[2][1:].tolist()
        lines = sorted(q for q in st if q[2] <= 3 * k + 1)
        grey = None
        best = None
        for i, a in enumerate(lines[:60]):
            for b in lines[i + 1:60]:
                d = b[0] - a[0]
                if d > 32 * k:
                    break
                top, end = max(a[1], b[1]), min(a[1] + a[3], b[1] + b[3])
                tall = max(a[1] + a[3], b[1] + b[3]) - min(a[1], b[1])
                if d < 4 * k or not 15 * d <= end - top <= 34 * d or end - top < 0.85 * tall:
                    continue
                x0, x1 = a[0] + a[2], b[0]
                if x1 - x0 < 3:
                    continue
                # The green cap is at the very top
                cap = img[max(0, top - (end - top) // 9):top + (end - top) // 20 + 1, x0:x1].astype(np.float32).mean(1)
                if (cap[:, 1] - np.maximum(cap[:, 0], cap[:, 2]) > 14).sum() < 2:
                    continue
                if grey is None:
                    grey = img.astype(np.float32).mean(2)
                q, n = grey[top:end, x0:x1], max(1, (x1 - x0) // 3)
                left, right = q[:, :n].mean(1), q[:, -n:].mean(1)
                full = (right > 80) & (right - left > 0.1 * right) | (np.minimum(left, right) > 190)
                # Filled from the bottom to the cut, empty above
                good = np.concatenate([[0], np.cumsum(~full)]) + np.concatenate([np.cumsum(full[::-1])[::-1], [0]])
                cut = int(np.argmax(good))
                fit = good[cut] / len(full)
                if fit > 0.88 and (best is None or fit > best[0]):
                    whole = (end - top) * 1.05                 # at the top the green cap covers the lines a little
                    best = fit, ((a[0] + b[0]) / 2 / self.f, end / self.f, tall / self.f,
                                 float(min(1.0, (len(full) - cut) / whole)), 2)
        return [best[1]] if best else self._slim(img, v, near, k)

    def _slim(self, img, v, near, k):
        """The same meter when it is tiny (camera far away) or the lines break off in front of black and behind text. The
        green cap at the top and the lower end of the white filling give support."""
        n = max(10, round(13 * k))
        m = ((v < 45) & (near > v + 12)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(3, round(4 * k)), 1), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))
        st = cv2.connectedComponentsWithStats(m, connectivity=4)[2][1:]
        st = st[st[:, 2] <= 3 * k + 1]
        st = st[np.argsort(-st[:, 3], kind="stable")[:160]]
        if len(st) < 2:
            return []
        # All pairs at once: the distance fits and both lines are side by side
        x, y, w, h = st[:, :4].T
        gap = x[None] - (x + w)[:, None]
        wide = x[None] + w[None] / 2 - (x + w / 2)[:, None]
        both = np.minimum((y + h)[None], (y + h)[:, None]) - np.maximum(y[None], y[:, None])
        green = cv2.subtract(img[..., 1], cv2.max(img[..., 0], img[..., 2])) > 3
        done, best = set(), None
        for i, j in np.argwhere((gap >= 2) & (wide >= 3) & (wide <= 32 * k) & (both >= n // 2)).tolist():
            a, b, d = st[i], st[j], wide[i, j]
            xl, xr = int(a[0] + a[2] // 2), int(b[0] + b[2] // 2)
            low, high = int(min(a[1], b[1])), int(max(a[1] + a[3], b[1] + b[3]))
            y0 = max(0, round(low - 34 * d))
            if (xl, xr, low) in done or np.count_nonzero(green[y0:high, (xl + xr) // 2]) < 2:
                continue
            done.add((xl, xr, low))
            part = img[y0:round(high + 34 * d), xl + 1:xr].astype(np.int16)
            mid = part[:, part.shape[1] // 4:max(1, part.shape[1] - part.shape[1] // 4)].mean(1)
            tint = mid[:, 1] - np.maximum(mid[:, 0], mid[:, 2])
            caps = [(q[1], True) for q in runs(tint > 8) if q[1] - q[0] >= 2]
            # Pale cap: only if both lines start exactly there
            caps += [(q[1], False) for q in runs(tint > 3) if q[1] - q[0] >= 2
                     and max(abs(a[1] - y0 - q[1]), abs(b[1] - y0 - q[1])) <= max(4, d)]
            if not caps:
                continue
            rows = slice(y0, y0 + len(part))
            dark = (v[rows, max(0, xl - 1):xl + 2].min(1) < 60) & (v[rows, xr - 1:xr + 2].min(1) < 60)
            white = (mid.min(1) > 185) & (np.ptp(mid, axis=1) < 45) & dark
            full = [q for q in runs(white) if q[1] - q[0] >= max(3, 0.8 * d)]
            for top, clear in caps:
                for c, e in full:
                    # text in front can split the filling
                    tall = e - top
                    if not 15 * d <= tall <= 34 * d or c < top - 2 or not clear and min(a[3], b[3]) < 0.75 * tall:
                        continue
                    c = min(q[0] for q in full if q[1] <= e and q[0] >= top - 2 and white[q[0]:e].mean() > 0.75)
                    fit = dark[top:e].mean() - white[top:max(top + 1, c)].mean()
                    if fit > 0.8 and (best is None or fit > best[0]):
                        best = fit, ((xl + xr) / 2 / self.f, (y0 + e) / self.f, tall / self.f, float(min(1.0, (e - c) / tall)), 2)
        return [best[1]] if best else []

    def _empty_part(self, img):
        """In front of snow the white filling is not visible, but the dark empty part above it is. A light effect that
        has disappeared leaves such a spot too, so each one counts for itself."""
        now = img.min(2).astype(np.int16)
        m = ((self.light > 150) & (self.light - now > 60)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        out = []
        for x, y, w, h, a in cv2.connectedComponentsWithStats(m, connectivity=4)[2][1:].tolist():
            if not 9 <= w <= 24 or a < 0.85 * w * h:
                continue
            # the upper edge stays, the lower edge moves up
            known = [q for q in self.darks if abs(x + w / 2 - q[0]) <= 12 and abs(y - q[1]) <= 16]
            if known:
                q = min(known, key=lambda q: abs(x + w / 2 - q[0]) + abs(y - q[1]))
                q[:2] = x + w / 2, y
            elif 9 * w <= h <= 520:            # at the start it is long, narrow and almost empty
                q = [x + w / 2, y, 0]
                self.darks.append(q)
            else:
                continue
            q[2] = max(q[2], h, self.FULL + 14)
            out.append((q[0], y + q[2], q[2], min(1.0, max(0.0, 1 - h / q[2])), True))
        return out

    def _fill(self, img, x, y, w, h):
        bottom = y + h
        # At the top the filling turns grey (gradient): follow it further up
        c = img[:y, x + w // 4:x + w - w // 4].astype(np.int16).mean(1)
        grey = (c.min(1) > 75) & (np.ptp(c, axis=1) < 40)
        while y > 0 and grey[y - 1]:
            y -= 1
        h = bottom - y
        # look for the green cap above it
        top = max(0, round(bottom - 1.6 * self.full))
        c = img[top:y, x + w // 4:x + w - w // 4].astype(np.int16)
        full = self.full
        if c.size:
            c = c.mean(1)
            cap = runs(c[:, 1] - np.maximum(c[:, 0], c[:, 2]) > 22)
            cap = [p for p in cap if 5 * self.s <= p[1] - p[0] <= 26 * self.s]
            if cap:
                full = bottom - (top + cap[-1][0])
        return min(1.0, h / full)
