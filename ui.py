"""Look of the main window: dark window with its own title bar, switches, buttons and dialogs.

All sizes are pixels of the design (1402 wide) and are converted to the screen. Shapes are drawn by PIL at four times
the size (smooth edges), text is drawn by Tk itself."""
import ctypes
import math
import tkinter as tk
import tkinter.font as tkfont
from ctypes import wintypes

from PIL import Image, ImageDraw, ImageTk

BACK = "#0B1220"        # background
CARD = "#172233"        # settings
ACCENT = "#00C8E8"      # accent
ACTIVE = "#34D399"      # active
TEXT = "#F1F5F9"        # text
# derived from these
STRIP, LINE, EDGE = "#111B2C", "#2A394F", "#3B4D67"
FIELD, HOVER = "#203047", "#2A3E5B"
DIM, OFF, BUSY, RED = "#A9B6C8", "#475569", "#FBBF24", "#E5484D"
W, H = 1402, 1122
SS = 4


def rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def mix(a, b, t):
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(rgb(a), rgb(b)))


def box(w, h, r, fill, edge=None, line=1, fill2=None):
    """Rounded rectangle; with fill2 as a gradient from top to bottom."""
    w, h = max(2, round(w)), max(2, round(h))
    big = (w * SS, h * SS)

    def mask(inset, rad):
        m = Image.new("L", big, 0)
        ImageDraw.Draw(m).rounded_rectangle((inset, inset, big[0] - 1 - inset, big[1] - 1 - inset), max(0, rad), 255)
        return m
    if fill2:
        grad = Image.new("RGB", (1, h))
        for y in range(h):
            grad.putpixel((0, y), rgb(mix(fill, fill2, y / max(1, h - 1))))
        body = grad.resize(big)
    else:
        body = Image.new("RGB", big, rgb(fill))
    out = Image.new("RGBA", big, (*rgb(edge or fill), 0))
    if edge:
        out.paste(Image.new("RGB", big, rgb(edge)), (0, 0), mask(0, r * SS))
        out.putalpha(mask(0, r * SS))
        inner = Image.new("RGBA", big)
        inner.paste(body, (0, 0))
        out.paste(inner.convert("RGB"), (0, 0), mask(line * SS, (r - line) * SS))
        out.putalpha(mask(0, r * SS))
    else:
        out = body.convert("RGBA")
        out.putalpha(mask(0, r * SS))
    return out.resize((w, h), Image.LANCZOS)


def switch(w, h, on):
    out = box(w, h, h / 2, ACTIVE if on else OFF, fill2=mix(ACTIVE, BACK, 0.18) if on else None)
    big = out.resize((out.width * SS, out.height * SS), Image.LANCZOS)
    r = big.height * 0.39
    cx = big.width - big.height * 0.52 if on else big.height * 0.52
    ImageDraw.Draw(big).ellipse((cx - r, big.height / 2 - r, cx + r, big.height / 2 + r), (255, 255, 255, 255))
    return big.resize(out.size, Image.LANCZOS)


def icon(name, size, color):
    """Simple line icon, drawn in a field of 24 x 24."""
    size = max(8, round(size))
    n = size * 8
    u = n / 24
    m = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(m)
    t = round(2 * u)

    def line(*pts):
        p = [(x * u, y * u) for x, y in pts]
        d.line(p, 255, t, joint="curve")
        for x, y in p:
            d.ellipse((x - t / 2, y - t / 2, x + t / 2, y + t / 2), 255)

    def ring(cx, cy, r, a=0, b=360):
        d.arc([(cx - r) * u - t / 2, (cy - r) * u - t / 2, (cx + r) * u + t / 2, (cy + r) * u + t / 2], a, b, 255, t)
    if name == "gear":
        def wheel(outer, root, tip, foot, value):
            pts = []
            for i in range(8):
                a = math.pi / 4 * i
                for ang, rad in ((-foot, root), (-tip, outer), (tip, outer), (foot, root)):
                    pts.append(((12 + rad * math.cos(a + ang)) * u, (12 + rad * math.sin(a + ang)) * u))
            d.polygon(pts, value)
        wheel(11, 8.4, 0.17, 0.27, 255)
        wheel(9.0, 6.5, 0.10, 0.22, 0)
        d.ellipse((5.6 * u, 5.6 * u, 18.4 * u, 18.4 * u), 0)
        ring(12, 12, 2.6)
    elif name == "reset":
        ring(12, 12.5, 8.5, 20, 315)
        line((20, 2.8), (20, 8.2), (14.6, 8.2))
    elif name == "screen":
        d.rounded_rectangle((2 * u, 3 * u, 22 * u, 17.5 * u), 2 * u, 255)
        d.rounded_rectangle((4 * u, 5 * u, 20 * u, 15.5 * u), 0.8 * u, 0)
        line((12, 17), (12, 20.5))
        line((7.5, 21), (16.5, 21))
    elif name == "lock":
        d.rounded_rectangle((4 * u, 10 * u, 20 * u, 22 * u), 2 * u, 255)
        d.rounded_rectangle((6 * u, 12 * u, 18 * u, 20 * u), 0.8 * u, 0)
        ring(12, 7, 4.2, 180, 360)
        line((7.8, 7), (7.8, 10.5))
        line((16.2, 7), (16.2, 10.5))
        d.ellipse((10.8 * u, 14.8 * u, 13.2 * u, 17.2 * u), 255)
    elif name == "play":
        d.polygon([(5 * u, 2.5 * u), (21 * u, 12 * u), (5 * u, 21.5 * u)], 255)
    elif name == "stop":
        d.rounded_rectangle((4.5 * u, 4.5 * u, 19.5 * u, 19.5 * u), 2 * u, 255)
    elif name == "load":
        line((12, 3), (12, 14.5))
        line((7, 9.8), (12, 14.8), (17, 9.8))
        line((3, 15.5), (3, 20.5), (21, 20.5), (21, 15.5))
    elif name == "next":
        line((3, 12), (21, 12))
        line((14.5, 5.5), (21, 12), (14.5, 18.5))
    elif name == "down":
        line((6, 9), (12, 15), (18, 9))
    elif name == "min":
        line((4, 12), (20, 12))
    elif name == "close":
        line((4.5, 4.5), (19.5, 19.5))
        line((19.5, 4.5), (4.5, 19.5))
    elif name == "dot":
        d.ellipse((2 * u, 2 * u, 22 * u, 22 * u), 255)
    out = Image.new("RGBA", (n, n), (*rgb(color), 255))
    out.putalpha(m)
    return out.resize((size, size), Image.LANCZOS)


class Board:
    """A canvas with the building blocks of the design."""

    def __init__(self, parent, k, w, h, fonts):
        self.k, self.fonts, self.pics = k, fonts, {}
        self.c = tk.Canvas(parent, width=round(w * k), height=round(h * k), bg=BACK, highlightthickness=0, bd=0)
        self.c.pack(fill="both", expand=True)

    def pic(self, make, *args):
        key = (make.__name__, *args)
        if key not in self.pics:
            self.pics[key] = ImageTk.PhotoImage(make(*args), master=self.c)
        return self.pics[key]

    def shape(self, x, y, w, h, r, fill, edge=None, fill2=None, tags=()):
        k = self.k
        im = self.pic(box, round(w * k), round(h * k), r * k, fill, edge, max(1, round(1.6 * k)), fill2)
        return self.c.create_image(round(x * k), round(y * k), image=im, anchor="nw", tags=tags)

    def sign(self, x, y, name, size, color, tags=()):
        """Icon, middle at x, y."""
        return self.c.create_image(round(x * self.k), round(y * self.k),
                                   image=self.pic(icon, name, round(size * self.k), color), tags=tags)

    def text(self, x, y, text, font="label", color=TEXT, anchor="w", tags=(), width=0):
        return self.c.create_text(round(x * self.k), round(y * self.k), text=text, font=self.fonts[font], fill=color,
                                  anchor=anchor, tags=tags, width=round(width * self.k), justify="left")

    def line(self, x1, x2, y, color=LINE, tags=()):
        self.c.create_line(round(x1 * self.k), round(y * self.k), round(x2 * self.k), round(y * self.k),
                           fill=color, tags=tags)

    def wide(self, text, font="label"):
        return self.fonts[font].measure(text) / self.k

    def click(self, tag, command, hover=None):
        """Released over the same element = click."""
        def over(on):
            self.c.configure(cursor="hand2" if on else "")
            if hover:
                hover(on)

        def up(e):
            a = self.c.bbox(tag)
            if a and a[0] <= self.c.canvasx(e.x) <= a[2] and a[1] <= self.c.canvasy(e.y) <= a[3]:
                # only after the event: Tk crashes when a click destroys its own canvas
                self.c.after(1, command)
        self.c.tag_bind(tag, "<Enter>", lambda e: over(True))
        self.c.tag_bind(tag, "<Leave>", lambda e: over(False))
        self.c.tag_bind(tag, "<ButtonRelease-1>", up)

    def button(self, tag, x, y, w, h, text, command, sign=None, primary=False, tags=()):
        """Button with an icon to the left of the centred text."""
        t = (*tags, tag)
        looks = [(ACCENT, None, mix(ACCENT, BACK, 0.35)), (mix(ACCENT, TEXT, 0.2), None, mix(ACCENT, BACK, 0.22))] \
            if primary else [(FIELD, EDGE, None), (HOVER, ACCENT, None)]
        body = self.shape(x, y, w, h, 12, looks[0][0], looks[0][1], looks[0][2], t)
        font = "start" if tag == "start" else "label"
        size = 44 if tag == "start" else 42
        full = self.wide(text, font) + (size + 26 if sign else 0)
        left = x + (w - full) / 2
        if sign:
            self.sign(left + size / 2, y + h / 2, sign, size, TEXT if primary else ACCENT, (*t, tag + "_sign"))
            left += size + 26
        self.text(left, y + h / 2, text, font, tags=(*t, tag + "_text"))
        k = self.k

        def hover(on):
            f, e, f2 = looks[on]
            self.c.itemconfig(body, image=self.pic(box, round(w * k), round(h * k), 12 * k, f, e,
                                                   max(1, round(1.6 * k)), f2))
        self.click(tag, command, hover)

    def toggle(self, tag, x, y, var, command, label, sub=None, tags=()):
        """Switch with a label; x, y = left, middle."""
        t = (*tags, tag)
        size = round(82 * self.k), round(43 * self.k)
        item = self.c.create_image(round(x * self.k), round(y * self.k), anchor="w", tags=t,
                                   image=self.pic(switch, *size, bool(var.get())))
        self.text(x + 118, y - (17 if sub else 0), label, tags=t)
        if sub:
            self.text(x + 118, y + 19, sub, "sub", DIM, tags=t)
        var.trace_add("write", lambda *_: self.c.itemconfig(item, image=self.pic(switch, *size, bool(var.get()))))

        def flip():
            var.set(not var.get())
            command()
        self.click(tag, flip)


class Window:
    """Main window without the Windows frame: own title bar, still in the taskbar."""

    def __init__(self, title, ico=None):
        self.root = root = tk.Tk()
        root.withdraw()
        root.title(title)
        root.configure(bg=BACK)
        if ico and ico.exists():
            root.iconbitmap(str(ico))
        self.ico = ico
        self.dpi = round(root.winfo_fpixels("1i"))
        self.k = self.fit(root.winfo_screenwidth(), root.winfo_screenheight())
        have = set(tkfont.families(root))
        semi = "Segoe UI Semibold" if "Segoe UI Semibold" in have else "Segoe UI"
        self.sizes = dict(title=42, start=42, head=36, label=32, sub=27, text=31)
        self.fonts = {n: tkfont.Font(root, family="Segoe UI" if n in ("sub", "text") else semi, size=-max(9, round(s * self.k)))
                      for n, s in self.sizes.items()}
        self.modal = 0
        self.extra = 0                     # how much taller the status line currently is than in the design
        self.popup = None
        self.front = []                    # open dialogs with their shade: [(shade, dialog), ...]
        self.on_close = root.destroy
        self._paper()
        root.bind("<Escape>", lambda e: self._shut())
        root.overrideredirect(True)

    def fit(self, wide, high):
        """Size of the drawing: follows the Windows scaling, but never larger than the screen."""
        return min(0.47 * self.dpi / 96, high * 0.86 / H, wide * 0.94 / W)

    def _paper(self):
        self.board = b = Board(self.root, self.k, W, H, self.fonts)
        self.c = b.c
        self.c.bind("<Button-1>", self._beside)
        self._bar(b, self.root.title(), self.ico)

    def screen(self):
        """(dpi, x, y, width, height) of the screen the window is on. None = Windows does not tell."""
        u = ctypes.WinDLL("user32")
        try:
            u.GetDpiForWindow.argtypes = [wintypes.HWND]
            dpi = u.GetDpiForWindow(self.hwnd)
        except AttributeError:                                      # before Windows 10 version 1607
            return None
        u.MonitorFromWindow.argtypes, u.MonitorFromWindow.restype = [wintypes.HWND, wintypes.DWORD], wintypes.HMONITOR
        u.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.c_void_p]
        info = (wintypes.DWORD * 10)(40)
        if not dpi or not u.GetMonitorInfoW(u.MonitorFromWindow(self.hwnd, 2), info):
            return None
        a, b, c, d = ctypes.cast(info, ctypes.POINTER(ctypes.c_long * 10)).contents[1:5]
        return dpi, a, b, c - a, d - b

    def rescale(self, build):
        """Different Windows scaling or resolution, or dragged to another screen: draw everything in the new
                size. build draws the content. True = something has changed."""
        if self.front or self.modal or self.popup or self.small() or ctypes.windll.user32.GetAsyncKeyState(1) & 0x8000:
            return False                                            # not while dragging or during a question
        now = self.screen()
        if now is None:
            return False
        dpi, x, y, wide, high = now
        self.dpi, was = dpi, self.dpi
        k = self.fit(wide, high)
        if dpi == was and abs(k / self.k - 1) < 0.02:
            return False
        self.k = k
        for n, s in self.sizes.items():
            self.fonts[n].configure(size=-max(9, round(s * k)))
        old, close, self.extra, self.shown = self.c, self.on_close, 0, None
        old.destroy()
        self._paper()
        self.on_close = close
        build()
        self.frame = self.c.create_rectangle(0, 0, 1, 1, outline=EDGE)
        self._size()
        w, h = round(W * k), round(H * k)
        r = self.root
        r.geometry("+%d+%d" % (max(x, min(r.winfo_x(), x + wide - w)), max(y, min(r.winfo_y(), y + high - h))))
        return True

    def _bar(self, b, title, ico):
        c = b.c
        x = 44
        c.create_rectangle(0, 0, W * self.k, 83 * self.k, fill=BACK, width=0, tags="drag")
        if ico and ico.exists():
            im = Image.open(ico)
            im.size = max(im.info["sizes"])
            n = round(64 * self.k)
            self.logo = ImageTk.PhotoImage(im.convert("RGBA").resize((n, n), Image.LANCZOS), master=self.root)
            c.create_image(round(42 * self.k), round(42 * self.k), image=self.logo, anchor="w", tags="drag")
            x = 130
        b.text(x, 41, title, "title", tags="drag")
        c.tag_bind("drag", "<Button-1>", self._grab)
        c.tag_bind("drag", "<B1-Motion>", self._drag)
        for tag, px, name, act, color in (("w_min", 1245, "min", self.minimize, TEXT),
                                          ("w_close", 1350, "close", lambda: self.on_close(), RED)):
            c.create_rectangle((px - 50) * self.k, 4, (px + 50) * self.k, 80 * self.k, fill=BACK, width=0,
                               tags=(tag, tag + "_b"))
            b.sign(px, 41, name, 36, TEXT, tag)
            b.click(tag, act, lambda on, t=tag, n=name: c.itemconfig(
                t + "_b", fill=(RED if n == "close" else HOVER) if on else BACK))
        b.line(0, W, 83)

    def _grab(self, e):
        self.at = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag(self, e):
        self.root.geometry("+%d+%d" % (e.x_root - self.at[0], e.y_root - self.at[1]))

    def status_ui(self):
        """Line below the title: dot, message on the left, state on the right."""
        b, k = self.board, self.k
        self.strip = self.c.create_rectangle(0, round(84 * k), round(W * k), round(153 * k), fill=STRIP, width=0)
        self.dot = b.sign(58, 120, "dot", 28, OFF)
        self.note = b.text(92, 99, "", "text", anchor="nw", width=960)
        self.right = b.text(1362, 120, "", "sub", DIM, "e")
        self.shown = None

    def status(self, text, right, color, primary):
        """Called often, only draws on a change. Long messages make the line taller."""
        if (text, right, color, primary) == self.shown:
            return
        self.shown = (text, right, color, primary)
        c, k = self.c, self.k
        c.itemconfig(self.note, text=text)
        c.itemconfig(self.right, text=right)
        c.itemconfig(self.dot, image=self.board.pic(icon, "dot", round(28 * k), color))
        c.itemconfig("start_text", text="Stop (F1)" if primary == "stop" else "Start (F1)")
        c.itemconfig("start_sign", image=self.board.pic(icon, primary, round(44 * k), TEXT))
        a = c.bbox(self.note)
        one = self.fonts["text"].metrics("linespace")
        c.coords(self.note, round(92 * k), round(120 * k - one / 2))
        extra = max(0, (a[3] - a[1] if a else 0) - one - 4)
        if extra != self.extra:
            c.move("body", 0, extra - self.extra)
            self.extra = extra
            c.coords(self.strip, 0, round(84 * k), round(W * k), round(153 * k) + extra)
            self._size()

    def _size(self):
        w, h = round(W * self.k), round(H * self.k) + self.extra
        self.c.configure(width=w, height=h)
        self.c.coords(self.frame, 0, 0, w - 1, h - 1)
        self.root.geometry("%dx%d" % (w, h))

    def show(self):
        """Finished drawing: show it in the middle and put it into the taskbar."""
        self.frame = self.c.create_rectangle(0, 0, 1, 1, outline=EDGE)
        self._size()
        r = self.root
        w, h = round(W * self.k), round(H * self.k)
        r.geometry("+%d+%d" % ((r.winfo_screenwidth() - w) // 2, max(0, (r.winfo_screenheight() - h) // 2 - 20)))
        r.update_idletasks()
        u = ctypes.windll.user32
        u.GetParent.restype = wintypes.HWND
        u.GetParent.argtypes = [wintypes.HWND]
        self.hwnd = wintypes.HWND(u.GetParent(r.winfo_id()) or r.winfo_id())
        u.SetWindowLongW(self.hwnd, -20, (u.GetWindowLongW(self.hwnd, -20) & ~0x80) | 0x40000)    # WS_EX_APPWINDOW
        u.SetWindowLongW(self.hwnd, -16, u.GetWindowLongW(self.hwnd, -16) | 0x20000 | 0x80000)    # can be minimised
        try:                                                                                      # Windows 11: round
            ctypes.windll.dwmapi.DwmSetWindowAttribute(self.hwnd, 33, ctypes.byref(ctypes.c_int(2)), 4)
        except OSError:
            pass
        r.deiconify()
        r.lift()
        r.focus_force()

    def minimize(self):
        self._shut()
        ctypes.windll.user32.ShowWindow(self.hwnd, 7)            # without activating another window

    def small(self):
        return bool(ctypes.windll.user32.IsIconic(self.hwnd))

    @staticmethod
    def _hwnd(top):
        u = ctypes.windll.user32
        return u.GetParent(top.winfo_id()) or top.winfo_id()

    def attach(self, dark, top):
        """Tell Windows that main window, shade and dialog belong together. Tk does not do that for windows without a
        frame: the dialog could disappear behind the locked main window, and then nothing worked any more."""
        own = ctypes.WinDLL("user32")
        put = getattr(own, "SetWindowLongPtrW", own.SetWindowLongW)
        put.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        put.restype = ctypes.c_void_p
        put(self._hwnd(dark), -8, self.hwnd.value)                  # GWLP_HWNDPARENT = owner
        put(self._hwnd(top), -8, self._hwnd(dark))
        self.front.append((dark, top))
        self.guard()

    def detach(self, top):
        self.front = [p for p in self.front if p[1] is not top]

    def guard(self):
        """Safety net, several times per second: an open dialog is visible and at the very front."""
        if not self.front or self.small():
            return
        u = ctypes.WinDLL("user32")
        u.GetWindow.argtypes, u.GetWindow.restype = [wintypes.HWND, ctypes.c_uint], wintypes.HWND
        u.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND] + [ctypes.c_int] * 4 + [ctypes.c_uint]
        line = [self.hwnd.value]
        for dark, top in self.front:
            if dark.winfo_exists() and top.winfo_exists():
                line += [self._hwnd(dark), self._hwnd(top)]
        for under, over in zip(line, line[1:]):
            h = u.GetWindow(under, 3)                               # GW_HWNDPREV: everything in front of it
            while h and h != over:
                h = u.GetWindow(h, 3)
            if not h or not u.IsWindowVisible(over):
                for w in line[1:]:
                    u.SetWindowPos(w, 0, 0, 0, 0, 0, 0x1 | 0x2 | 0x10 | 0x40)      # to the front, without size/position/focus
                return

    def restore(self):
        if ctypes.windll.user32.IsIconic(self.hwnd):
            ctypes.windll.user32.ShowWindow(self.hwnd, 9)

    # -------------------------------------------------------------- drop-down list
    def choice(self, tag, x, y, w, h, var, values, command, tags=()):
        b = self.board
        t = (*tags, tag)
        nice = lambda v: v.replace("x", " × ") if v[:1].isdigit() else v
        body = b.shape(x, y, w, h, 12, FIELD, EDGE, tags=t)
        label = b.text(x + 26, y + h / 2, nice(var.get()), tags=t)
        b.sign(x + w - 30, y + h / 2, "down", 30, TEXT, t)
        var.trace_add("write", lambda *_: self.c.itemconfig(label, text=nice(var.get())))
        k = self.k

        def pick(v):
            self._shut()
            var.set(v)
            command(v)

        def open_():
            """The list is inside the window itself: a separate window without a frame sometimes opened behind it."""
            was, _ = self.popup, self._shut()
            if was == tag:
                return
            self.popup = tag
            row, extra = 58, self.extra / k
            cols = 1 if len(values) <= 12 else 2           # long lists in two columns, to the left
            deep = -(-len(values) // cols)
            tall = row * deep + 8
            left = x - (cols - 1) * w
            top = y + h + 4 if y + h + 4 + tall < H else y - tall - 4
            b.shape(left, top + extra, w * cols, tall, 12, FIELD, ACCENT, tags=(*tags, "list"))
            for i, v in enumerate(values):
                one, at, x0 = "list_%d" % i, top + 4 + i % deep * row + extra, left + i // deep * w
                back = self.c.create_rectangle(round((x0 + 5) * k), round(at * k), round((x0 + w - 5) * k),
                                               round((at + row) * k), fill=FIELD, width=0, tags=(*tags, "list", one))
                b.text(x0 + 26, at + row / 2, nice(v), color=ACCENT if v == var.get() else TEXT, tags=(*tags, "list", one))
                b.click(one, lambda v=v: pick(v), lambda on, back=back: self.c.itemconfig(back, fill=HOVER if on else FIELD))

        def hover(on):
            self.c.itemconfig(body, image=b.pic(box, round(w * k), round(h * k), 12 * k, HOVER if on else FIELD,
                                                ACCENT if on else EDGE, max(1, round(1.6 * k)), None))
        b.click(tag, open_, hover)

    def _shut(self):
        if self.popup:
            self.c.delete("list")
            self.c.configure(cursor="")
            self.popup = None

    def _beside(self, _):
        """A click beside the open list closes it."""
        if self.popup and not {"list", self.popup} & set(self.c.gettags("current")):
            self._shut()

    # -------------------------------------------------------------- dialogs
    def dialog(self, title, text, buttons, cancel, entry=False):
        """Asks in the design of the window. buttons = ((text, answer), ...), the first is highlighted (Enter)."""
        self._shut()
        self.restore()
        top = tk.Toplevel(self.root, bg=BACK)
        top.withdraw()
        top.overrideredirect(True)
        top.title(title)
        w = 1080
        b = Board(top, self.k, w, 100, self.fonts)
        k, c = self.k, b.c
        got = [cancel]
        b.shape(40, 38, 8, 36, 4, ACCENT)
        b.text(66, 56, title, "head")
        b.line(0, w, 104)
        body = b.text(42, 132, text, "text", anchor="nw", width=w - 84)
        y = c.bbox(body)[3] / k + 28
        field = None
        if entry:
            b.shape(42, y, w - 84, 70, 12, FIELD, EDGE)
            field = tk.Entry(c, show="•", font=self.fonts["text"], bg=FIELD, fg=TEXT, insertbackground=TEXT, bd=0,
                             highlightthickness=0, selectbackground=ACCENT, selectforeground=BACK)
            c.create_window(round(66 * k), round((y + 35) * k), window=field, anchor="w", width=round((w - 132) * k))
            y += 98

        def done(value):
            got[0] = field.get() if field is not None and value is True else value
            top.destroy()
        each = [max(210, b.wide(t) + 80) for t, _ in buttons]
        if sum(each) + 22 * (len(each) - 1) > w - 84:
            each = [b.wide(t) + 48 for t, _ in buttons]
        x = w - 42 - sum(each) - 22 * (len(each) - 1)
        for i, (t, value) in enumerate(buttons):
            b.button("d%d" % i, x, y, each[i], 72, t, lambda v=value: done(v), primary=i == 0)
            x += each[i] + 22
        h = round((y + 72 + 36) * k)
        c.configure(height=h)
        c.create_rectangle(0, 0, round(w * k) - 1, h - 1, outline=EDGE)
        r = self.root
        px = r.winfo_x() + (r.winfo_width() - round(w * k)) // 2
        py = r.winfo_y() + (r.winfo_height() - h) // 2
        top.geometry("%dx%d+%d+%d" % (round(w * k), h, max(0, px), max(0, min(py, r.winfo_screenheight() - h - 50))))
        top.transient(r)
        top.bind("<Return>", lambda e: done(buttons[0][1]))
        top.bind("<Escape>", lambda e: done(cancel))
        self._ask(top, field)
        return got[0]

    def shade(self):
        """Darken the main window while something is open in front of it."""
        r = self.root
        s = tk.Toplevel(r, bg="#000000")
        s.withdraw()
        s.overrideredirect(True)
        s.attributes("-alpha", 0.55)
        s.geometry("%dx%d+%d+%d" % (r.winfo_width(), r.winfo_height(), r.winfo_x(), r.winfo_y()))
        s.transient(r)
        s.deiconify()
        s.lift()
        return s

    def _ask(self, top, field=None):
        """Show the dialog and wait until it is closed."""
        self.modal += 1
        dark = self.shade()
        try:
            top.deiconify()
            top.lift()
            self.attach(dark, top)
            top.update_idletasks()
            top.grab_set()
            (field or top).focus_force()
            self.root.wait_window(top)
        finally:
            self.modal -= 1
            self.detach(top)
            if top.winfo_exists():                  # error while showing: do not leave anything locked
                top.destroy()
            dark.destroy()

    def askyesno(self, title, text):
        return self.dialog(title, text, (("Yes", True), ("No", False)), False)

    def askyesnocancel(self, title, text):
        return self.dialog(title, text, (("Yes", True), ("No", False), ("Cancel", None)), None)

    def showinfo(self, title, text):
        self.dialog(title, text, (("OK", None),), None)

    showwarning = showinfo

    def askstring(self, title, text):
        """Password field. None = cancelled."""
        return self.dialog(title, text, (("Save", True), ("Cancel", None)), None, entry=True)


