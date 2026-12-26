"""Remembers for every rod what was learned while reeling. A rod is recognised by its name in the hotbar slot."""
import json
import time

import cv2
import numpy as np

SIDE = 48                # picture of the slot, in dots
MOST = 60                # how many rods are remembered


def slot_print(img, slot):
    """Text in the slot as a black and white picture. slot = result of selected_slot. None = nothing to read."""
    _, x, y, d = slot
    k = max(3, round(d * 0.06))
    q = img[y + k:y + d - k, x + k:x + d - k]
    if min(q.shape[:2]) < 20:
        return None
    m = q.max(2).astype(np.float32)
    c = round(len(m) * 0.25)
    m[:c, :c] = 0                                    # the slot number is the same for every rod
    m = cv2.resize((m > 165).astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA) > 0.4
    return m if 0.02 < m.mean() < 0.5 else None


def likeness(a, b):
    """0..1, an offset of one or two dots does not matter."""
    soft = np.ones((3, 3), np.uint8)
    p, q = a.astype(np.uint8), b.astype(np.uint8)
    fat_p, fat_q = cv2.dilate(p, soft), cv2.dilate(q, soft)
    return float(min((p & fat_q).sum() / max(1, p.sum()), (q & fat_p).sum() / max(1, q.sum())))


class Rods:
    SAME = 0.85

    def __init__(self, path):
        self.path = path
        self.all = []
        self.now = None          # the rod in hand
        try:
            for r in json.loads(path.read_text(encoding="utf-8"))["rods"]:
                bits = np.unpackbits(np.frombuffer(bytes.fromhex(r["picture"]), np.uint8))
                known = r.get("framed")
                if len(bits) != SIDE * SIDE or not 0.25 < float(r["pace"]) < 8:
                    continue
                if known and not ([len(q) for q in known[:3]] == [3, 3, 3] and 50 < float(known[3]) < 950):
                    known = None
                self.all.append({"m": bits.reshape(SIDE, SIDE).astype(bool), "pace": float(r["pace"]), "framed": known,
                                 "fish": int(r.get("fish", 0)), "last": float(r.get("last", 0))})
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            pass                 # no file or a broken one: learn again

    def look(self, img, slot):
        """Find out which rod is in hand. True = a different one than before."""
        m = slot_print(img, slot) if slot else None
        if m is None:
            return False
        if self.now is not None and likeness(m, self.now["m"]) >= self.SAME:
            return False
        best = max(self.all, key=lambda r: likeness(m, r["m"]), default=None)
        if best is None or likeness(m, best["m"]) < self.SAME:
            best = {"m": m, "pace": None, "framed": None, "fish": 0, "last": 0.0}
        self.now = best
        return True

    def learned(self, accel, known):
        """Remember after a good catch."""
        r = self.now
        if r is None:
            return
        r["pace"], r["last"] = float(accel), time.time()
        r["framed"] = known or r["framed"]
        r["fish"] += 1
        if not any(r is q for q in self.all):
            self.all.append(r)
        self.all = sorted(self.all, key=lambda q: -q["last"])[:MOST]
        out = [{"picture": np.packbits(q["m"]).tobytes().hex(), "pace": round(q["pace"], 3), "framed": q["framed"],
                "fish": q["fish"], "last": round(q["last"])} for q in self.all]
        new = self.path.with_suffix(".new")
        try:
            new.write_text(json.dumps({"rods": out}), encoding="utf-8")
            new.replace(self.path)
        except OSError:
            pass                 # not important enough to stop fishing for it
