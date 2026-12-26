"""Log of the fishing: what did the macro see, what did it do, what came out of it?

Helps to find out why something does not work on another PC. Everything stays on this PC until somebody sends the
report (F7) themselves. Written in a separate thread so that fishing does not slow down."""
import ctypes
import json
import os
import queue
import sys
import threading
import time
import zipfile
from pathlib import Path

import cv2

from paths import DATA
from version import VERSION

FOLDER = DATA / "logs"
REPORTS = DATA / "reports"
LOG_MAX = 1_000_000
PICTURES = 24                       # how many pictures are kept in total
SECRET = ("bg_pw", "bg_pw_made", "bg_link", "dc_hook")     # never goes into the report


class Trace:
    def __init__(self, name="fishing"):
        self.name, self.path = name, FOLDER / (name + ".log")
        self.jobs = queue.Queue(400)
        self.last = {}
        self.clear()
        threading.Thread(target=self._work, daemon=True).start()

    def clear(self):
        """Counters for the guess, new on every start."""
        self.n = dict(casts=0, meter=0, reels=0, good_reels=0, shakes=0, shake_clicks=0, clicks=0, refused=0, black=0, views=0,
                      no_window=0, seen_window=0, timeouts=0, swapped=0, errors=0)
        self.pictures = 0

    # ---------------------------------------------------------- writing
    def _put(self, job):
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            pass                      # better lose a line than slow down the fishing

    def log(self, what, **kw):
        now = time.time()
        line = "%s.%03d %-9s %s" % (time.strftime("%m-%d %H:%M:%S", time.localtime(now)), now % 1 * 1000, what, " ".join(
            "%s=%s" % (k, ("%.3f" % v).rstrip("0").rstrip(".") if isinstance(v, float) else v) for k, v in kw.items()))
        self._put(("line", line.rstrip()))

    def change(self, key, value, what, **kw):
        """Only write when something has changed."""
        if key not in self.last or self.last[key] != value:
            self.last[key] = value
            self.log(what, **kw)

    def picture(self, name, img, limit=6):
        """Picture of the Roblox window for a problem. Only a few per start."""
        if img is None or self.pictures >= limit:
            return
        self.pictures += 1
        file = "%s_%s_%d.jpg" % (time.strftime("%m%d_%H%M%S"), name, self.pictures)
        self.log("PICTURE", file=file)
        self._put(("picture", (file, img.copy())))

    def _work(self):
        while True:
            kind, value = self.jobs.get()
            try:
                FOLDER.mkdir(parents=True, exist_ok=True)
                if kind == "line":
                    if self.path.exists() and self.path.stat().st_size > LOG_MAX:
                        os.replace(self.path, self.path.with_suffix(".old.log"))
                    with self.path.open("a", encoding="utf-8") as f:
                        f.write(value + "\n")
                elif kind == "picture":
                    ok, buf = cv2.imencode(".jpg", value[1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if ok:
                        (FOLDER / value[0]).write_bytes(buf.tobytes())
                    old = sorted(FOLDER.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
                    for p in old[:-PICTURES]:
                        p.unlink()
                elif kind == "flush":
                    value.set()
            except Exception:
                pass                  # the log must never break anything

    def flush(self, wait_s=3.0):
        done = threading.Event()
        self._put(("flush", done))
        done.wait(wait_s)

    # ---------------------------------------------------------- start and end
    def begin(self, cfg):
        self.clear()
        self.last.clear()
        self.log("=" * 9)
        pc = system()
        self.n["swapped"] = int(pc.get("mouse_swapped", False))
        self.log("START", version=VERSION, **pc)
        self.log("CONFIG", **{k: json.dumps(v) for k, v in cfg.items() if k not in SECRET})

    def end(self):
        self.log("STOP", **{k: v for k, v in self.n.items() if v})
        for text in self.verdict():
            self.log("GUESS", text=text)
        self._put(("line", ""))
        try:                              # for the report, even if the macro was restarted in the meantime
            FOLDER.mkdir(parents=True, exist_ok=True)
            (FOLDER / (self.name + ".guess.txt")).write_text(
                time.strftime("Last run %Y-%m-%d %H:%M\n") + "\n".join("- " + t for t in self.verdict()), "utf-8")
        except OSError:
            pass

    def verdict(self):
        """What is probably wrong here, in plain English. Most important first."""
        n, out = self.n, []
        if n["no_window"] and not n["seen_window"]:
            out.append("The Roblox window was never in front. Click into Roblox once after F1.")
        if n["views"] and n["black"] > n["views"] / 2:
            out.append("The macro only sees a black picture. Set Roblox to windowed mode (Alt+Enter) and turn off "
                       "overlays or recording programs.")
        if n["refused"] and n["refused"] >= n["clicks"] / 2:
            out.append("Windows does not accept the clicks. Roblox is probably running as administrator: start "
                       "Roblox normally.")
        if n["swapped"]:
            out.append("The left and right mouse buttons are swapped in Windows. Set left as the primary button in "
                       "the mouse settings.")
        if n["casts"] >= 2 and not n["meter"]:
            out.append("No cast meter was ever detected. Either the rod is not in hand (key 1), or the meter looks "
                       "different here.")
        if n["meter"] and n["timeouts"] and not n["reels"]:
            out.append("Casting works, but neither SHAKE nor the reel bar was detected afterwards.")
        if n["reels"] and n["good_reels"] < n["reels"] / 2:
            out.append("The reel bar is detected, but the fish often leaves the bar.")
        if n["errors"]:
            out.append("There was a program error, see the log.")
        return out or ["Nothing unusual."]


def system():
    """Key facts about the PC that matter for detecting and clicking. No names, no files."""
    u, out = ctypes.windll.user32, {}
    try:
        v = sys.getwindowsversion()
        out.update(windows="%d.%d.%d" % (v.major, v.minor, v.build), cores=os.cpu_count(),
                   admin=bool(ctypes.windll.shell32.IsUserAnAdmin()), mouse_swapped=bool(u.GetSystemMetrics(23)),
                   screens=u.GetSystemMetrics(80), main="%dx%d" % (u.GetSystemMetrics(0), u.GetSystemMetrics(1)),
                   all_screens="%dx%d%+d%+d" % tuple(u.GetSystemMetrics(i) for i in (78, 79, 76, 77)),
                   scaling="%d%%" % round(u.GetDpiForSystem() / 0.96),
                   keyboard="%04x" % (u.GetKeyboardLayout(0) & 0xFFFF))
    except (OSError, AttributeError) as e:
        out["error"] = type(e).__name__
    return out


def tail(path, size=600_000):
    data = path.read_bytes()[-size:]
    return data.decode("utf-8", "replace")


def report(cfg):
    """Packs everything needed for helping into a ZIP file. Password, webhook link and user name stay out."""
    hide = [(str(Path.home()), "<user folder>"), (json.dumps(str(Path.home()))[1:-1], "<user folder>")]
    hide += [(v, "<name>") for v in (os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")) if v and len(v) > 2]

    def clean(text):
        for a, b in hide:
            text = text.replace(a, b)
        return text
    REPORTS.mkdir(parents=True, exist_ok=True)
    target = REPORTS / time.strftime("Report_%Y-%m-%d_%H-%M-%S.zip")
    guess = [(n, FOLDER / (n + ".guess.txt")) for n in ("fishing", "background")]
    text = ["Benz Fisch Macro " + VERSION, time.strftime("Report from %Y-%m-%d %H:%M"), ""]
    for name, p in guess:
        if p.exists():
            text += ["Guess (%s): %s" % ("Background" if name == "background" else "normal", p.read_text("utf-8")), ""]
    text += ["PC: " + ", ".join("%s=%s" % x for x in system().items()), "",
             "Settings: " + json.dumps({k: v for k, v in cfg.items() if k not in SECRET}, ensure_ascii=False)]
    logs = [p for n in ("fishing", "background") for p in (FOLDER / (n + ".old.log"), FOLDER / (n + ".log"))]
    logs += [DATA / "freeze.txt"]
    shots = [p for f, pat in ((FOLDER, "*.jpg"), (DATA, "diagnosis_*.png")) for p in f.glob(pat)
             if time.time() - p.stat().st_mtime < 86400]
    shots = sorted(shots, key=lambda p: p.stat().st_mtime)[-16:]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Report.txt", clean("\n".join(text)))
        for p in logs:
            if p.exists():
                z.writestr(p.name, clean(tail(p)))
        if (DATA / "background.log").exists():
            z.writestr("second-session.log", clean(tail(DATA / "background.log")))
        for p in shots:
            z.write(p, "pictures/" + p.name)
            note = p.with_suffix(".txt")
            if note.exists():
                z.writestr("pictures/" + note.name, clean(note.read_text("utf-8", "replace")))
    for p in sorted(REPORTS.glob("Report_*.zip"))[:-5]:
        p.unlink()
    return target
