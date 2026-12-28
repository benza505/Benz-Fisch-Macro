"""Scan view: shows on top of the game where the macro looks and what it detects.

The window is see-through, lets all clicks pass and is missing in every screenshot. Otherwise the macro would read its
own markings. If Windows cannot do that (before version 2004), the view stays off.
As long as a window protected like this exists, NVIDIA refuses to record the screen. That is why the protection is
only on
while the markings are really visible."""
import ctypes
import time
import tkinter as tk
from ctypes import wintypes

HIDDEN = 0x11                # WDA_EXCLUDEFROMCAPTURE
CLEAR = "#010203"            # this colour is transparent
AWAY = "1x1+-32000+-32000"   # parking spot outside of every screen
AREA, RED, GREEN, ORANGE, YELLOW, BLUE, PINK = "#8FA3BF", "#FF3B3B", "#34D399", "#FF9F1C", "#FFE94A", "#38BDF8", "#E879F9"
LOOK, FOUND = 0.4, 0.3       # how long an area or a finding stays visible, seconds


class Marks:
    """What the macro is looking at and finding right now. Written by the macro, read by the window. Positions in pixels
    of the game."""

    def __init__(self):
        self.areas, self.found = {}, {}
        self.on = False

    def look(self, box):
        if self.on:
            if len(self.areas) > 30:
                now = time.perf_counter()
                self.areas = {b: t for b, t in self.areas.copy().items() if now - t < LOOK}
            self.areas[box] = time.perf_counter()

    def add(self, name, *shapes, keep=FOUND):
        """shapes: ("ring", x, y, r, colour) | ("box", x0, y0, x1, y1, colour) | ("line", x0, y0, x1, y1, colour) |
        ("text", x, y, text, colour)"""
        if self.on:
            self.found[name] = time.perf_counter() + keep, shapes

    def now(self):
        t = time.perf_counter()
        return ([b for b, seen in self.areas.copy().items() if t - seen < LOOK],
                [s for end, shapes in self.found.copy().values() if t < end for s in shapes])


class Overlay:
    """Created once while the main window is in front, and only moved after that: every time Tk shows a window it becomes
    the active one for a moment, and then the macro pauses because Roblox is no longer in front."""

    def __init__(self, root, scale=1.0):
        self.top = t = tk.Toplevel(root)
        t.withdraw()
        t.overrideredirect(True)
        t.configure(bg=CLEAR)
        t.attributes("-topmost", True, "-transparentcolor", CLEAR)
        self.c = tk.Canvas(t, bg=CLEAR, highlightthickness=0, bd=0)
        self.c.pack(fill="both", expand=True)
        self.sized(scale)
        self.place, self.shown = None, False
        self.u = u = ctypes.WinDLL("user32")
        u.GetParent.argtypes, u.GetParent.restype = [wintypes.HWND], wintypes.HWND
        u.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        u.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        u.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        u.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        t.geometry(AWAY)
        t.update_idletasks()
        self.works = self.protect()          # first invisible for screenshots, then show it
        if self.works:
            t.deiconify()
            t.update_idletasks()
            self.works = self.protect()
        self.guarded = True
        self.free()

    def sized(self, scale):
        self.font = "Segoe UI", -round(15 * max(1.0, scale)), "bold"

    def protect(self):
        """Let clicks through and hide from screenshots. False = Windows cannot do that."""
        u, h = self.u, self.u.GetParent(self.top.winfo_id()) or self.top.winfo_id()
        # click-through, layered, not in the taskbar, never active
        u.SetWindowLongW(h, -20, u.GetWindowLongW(h, -20) | 0x20 | 0x80000 | 0x80 | 0x08000000)
        u.SetWindowDisplayAffinity(h, HIDDEN)
        got = wintypes.DWORD()
        return bool(u.GetWindowDisplayAffinity(h, ctypes.byref(got))) and got.value == HIDDEN

    def free(self):
        """Remove the protection so that other programs can record. Only when the window is parked away."""
        if self.guarded:
            self.guarded = False
            self.u.SetWindowDisplayAffinity(self.u.GetParent(self.top.winfo_id()) or self.top.winfo_id(), 0)

    def hide(self):
        if self.shown:
            self.shown = False
            self.place = None
            self.c.delete("all")
            self.top.geometry(AWAY)
            self.top.update_idletasks()
        self.free()

    def close(self):
        self.top.destroy()

    def show(self, win, marks, names, note):
        """win: game window (x, y, width, height); names: {area: name}; note: what the macro is doing right now."""
        x, y, w, h = win
        if not self.works:
            return
        if not self.guarded:                     # protect first, show next time: Windows needs a moment for it
            self.guarded = True
            self.works = self.protect()
            return
        if win != self.place:
            self.works = self.protect()
            if not self.works:
                return self.hide()
            self.place = win
            self.top.geometry("%dx%d+%d+%d" % (w, h, x, y))
        self.c.delete("all")
        areas, found = marks.now()
        for a in areas:
            self.area(a, names.get(a), w, h)
        for s in found:
            self.shape(*s)
        self.text(12, h * 0.3, "Scan view · " + note, YELLOW)
        self.shown = True

    def area(self, box, name, w, h):
        a, b, c, d = box
        if name is None and (c - a < 0.99 * w or d - b < 0.99 * h):
            return                               # just a short look in between
        self.c.create_rectangle(a + 1, b + 1, c - 2, d - 2, outline=AREA, dash=(6, 5))
        self.text(a + 6, b + 14 if b < h / 2 or name is None else b - 12, name or "full screen: SHAKE and slots", AREA)

    def shape(self, kind, *v):
        c = self.c
        if kind == "ring":
            x, y, r, color = v
            c.create_oval(x - r, y - r, x + r, y + r, outline=color, width=4)
        elif kind == "box":
            c.create_rectangle(*v[:4], outline=v[4], width=3)
        elif kind == "line":
            c.create_line(*v[:4], fill=v[4], width=3)
        else:
            self.text(*v)

    def text(self, x, y, text, color):
        """Text on a dark background, otherwise its edges fray against the transparent colour."""
        item = self.c.create_text(x, y, text=text, fill=color, font=self.font, anchor="w")
        a, b, c, d = self.c.bbox(item)
        self.c.tag_lower(self.c.create_rectangle(a - 4, b - 1, c + 4, d + 1, fill="#0B1220", width=0), item)
