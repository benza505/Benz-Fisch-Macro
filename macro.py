"""Benz Fisch Macro - only reads the screen and uses mouse and keyboard.

F1 = start/stop, F7 = save a report, F8 = exit"""
import ctypes
import faulthandler
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import tempfile
import tkinter as tk
import traceback
from ctypes import wintypes
from pathlib import Path

import cv2
import mss
import mss.exception
import numpy as np

import background as bg
import discord
import paths
import scan
import trace_log as trace
import ui
from control import Controller
from paths import DATA, HERE, RES
from version import VERSION
from bands import BANDS
from games import GAMES, METEOR
from profiles import AUTO, CHOICES, NOT_ALONE, OTHER, PROFILES, SOUL_ROD, Judgement, own_reader
from rods import Rods
from vision import (KNOWN, PLACES, TRACK_W, AnyReader, CastMeter, ChainReader, InnerReader, Keeper, RedReader, ReelReader, ShakeFinder, locate_any,
                    locate_reel, locate_styled, progress, selected_slot, white_row)

CONFIG = DATA / "config.json"
DEFAULTS = {
    "auto_cast": True,        # cast by itself
    "rod_key": "1",           # key for the rod ("" = do not press)
    "rod": AUTO,              # a rod with its own template, or detect it automatically
    "auto_shake": True,       # click SHAKE with the mouse
    "cast_release": 0.96,     # cast meter: release from here (1 = full)
    "cast_random": True,      # sometimes cast perfect, sometimes in the middle
    "cast_perfect": 0.4,      # share of perfect casts
    "cast_range": [0.45, 0.88],  # power of the other casts
    "cast_delay": 1.2,        # pause after a catch, seconds
    "speed": False,           # speed mode: as fast as possible, only for good PCs
    "bite_timeout": 30.0,     # without SHAKE/reeling wait this long, then cast again
    "latency": 0.045,         # delay click -> visible, seconds
    "max_failed_casts": 8,    # then the macro stops, or pauses if it has already caught something
    "scan": False,            # show what the macro sees
    "bg_on": False,           # Roblox and macro in a second Windows session
    "bg_size": bg.DEFAULT_SIZE,  # screen size of that session
    "bg_link": "",            # private server link ("" = public server)
    "dc_on": False,           # messages to Discord
    "dc_hook": "",            # webhook link, encrypted by Windows
    "dc_min": 1000,           # post catches from this rarity on one by one (0 = all, -1 = none)
}

cv2.setNumThreads(2)          # do not take all cores away from the game

user32 = ctypes.windll.user32
user32.GetForegroundWindow.restype = wintypes.HWND
user32.FindWindowW.restype = wintypes.HWND
user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.IsHungAppWindow.argtypes = [wintypes.HWND]
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
VK_F1, VK_F7, VK_F8 = 0x70, 0x76, 0x77


def load_config():
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text(encoding="utf-8")))
    return cfg


def save_config(changes):
    """Only save what was changed, so new defaults still apply."""
    old = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
    old.update(changes)
    tmp = CONFIG.with_suffix(".%d.tmp" % os.getpid())     # never readable while half written
    tmp.write_text(json.dumps(old, indent=2), encoding="utf-8")
    for i in range(10):
        try:
            os.replace(tmp, CONFIG)
            return
        except PermissionError:          # is being read right now
            if i == 9:
                raise
            time.sleep(0.05)


# Keys as scan codes: "#" (German) and "\\" (English) are the same key


def press_scan(scan, hold=0.07):        # longer than one game frame at 15 FPS
    flags = 0x0008 | (0x0001 if scan > 0xFF else 0)
    user32.keybd_event(0, scan & 0xFF, flags, 0)
    time.sleep(hold)
    user32.keybd_event(0, scan & 0xFF, flags | 0x0002, 0)


def press_key(char):
    press_scan(user32.MapVirtualKeyW(ord(char.upper()), 0), 0.08)


class Mouse:
    def __init__(self):
        self.down = False
        self.since = 0.0
        self.landed = None           # did Windows accept the last press?

    def hold(self, on):
        if on != self.down:
            user32.mouse_event(0x0002 if on else 0x0004, 0, 0, 0, 0)
            self.down = on
            if on:
                self.since, self.landed = time.perf_counter(), None

    def strike(self, on, right=False):
        """Key for the minigame: space bar or right mouse button. The left one stays as it is."""
        if right:
            user32.mouse_event(0x0008 if on else 0x0010, 0, 0, 0, 0)
        else:
            user32.keybd_event(0, 0x39, 0x0008 | (0 if on else 0x0002), 0)

    def probe(self):
        """Once per press, shortly after: True/False, otherwise None. If Roblox runs as administrator, Windows drops the
        clicks without saying anything."""
        if not self.down or self.landed is not None or time.perf_counter() - self.since < 0.03:
            return None
        self.landed = any(user32.GetAsyncKeyState(b) & 0x8000 for b in (1, 2))
        return self.landed

    def move(self, x, y):
        user32.SetCursorPos(int(x), int(y))
        user32.mouse_event(0x0001, 1, 0, 0, 0)   # Roblox needs real movement
        time.sleep(0.01)
        user32.mouse_event(0x0001, -1, 0, 0, 0)


def discord_settings():
    """(link, limit) or None. Reads the file so that changes also apply in the second session at once."""
    cfg = load_config()
    link = bg.unprotect(cfg["dc_hook"]) if cfg["dc_on"] else ""
    return (link, cfg["dc_min"]) if link else None


SYSTEM_KEYS = (0x12, 0x5B, 0x5C, 0x2C)       # Alt, left and right Windows key, Print Screen
KEYS_REST = 1.5                             # click nothing for this long afterwards


class Paused(Exception):
    """Stopped, or Roblox is not in front."""


class Bot:
    LOOK = 0.08      # Speed mode: time between looks at the whole picture. Looking all the time cost a whole processor core
    def __init__(self, cfg, say, name="fishing"):
        self.cfg, self.tell = cfg, say
        self.running = False
        self.quit = False
        self.mouse = Mouse()
        self.ctrl = Controller(cfg["latency"])
        self.profile = None      # rod whose template matched last
        self.framed = None       # last reel bar with a frame that was read: colours and width
        self.rods = Rods(DATA / "rods.json")
        self.shake = ShakeFinder()
        self.size = None
        self.caught = 0
        self.need_rod = True     # take the rod before the first cast
        self.marks = scan.Marks()    # for the scan view
        self.need_setup = True   # reset before the run
        self.widths = []
        self.red = self.wide = None      # red bar or chains in this picture, known bar width
        self.chains = None               # only while reeling
        self.grab_time = 0.0
        self.dark_at = self.dark_since = -100.0      # since when Windows gives no picture
        self.other_slot = False  # something other than the rod in hand
        self.no_meter = 0        # casts in a row without a cast meter
        self.proven = False      # already caught something since the start? Then the setup is right
        self.blind = 0           # how often it waited because neither meter nor slot frame was visible
        self.rests = 0           # pauses in a row because nothing bites
        self.pause = 0.6         # speed mode: learned pause between catch and cast
        self.pause_min = 0.0     # below this the game was not ready yet
        self.early = 0           # how often in a row it cast too early
        self.doubt = False       # last quick cast without a meter: too early, or cast after all?
        self.power = 0.2         # cast power in speed mode
        self.unseen = 0          # valid casts in a row where the meter was not visible
        self.quick_catches = 0
        self.soul = None         # minigame of the Blackfairy Rod, only while reeling
        self.game = None         # minigames of other rods (games.py)
        self.calm = 0.0          # until then the fish marker may be covered for longer
        self.soul_lag = 0.0      # learned: press this much later (+) or earlier
        self.soul_right = False  # if the game does not react to the space bar: right mouse button
        self.pressed = None      # (since when, right mouse button) while the button is down
        self.fast = False        # the last catch was certain, so casting may be quick
        self.enough = 20 if name == "background" else 30    # frames per second; the second session shows 30 at most
        self.slow_reels = 0      # reels in a row with too few frames for speed mode
        self.rod_ok = False      # rod certainly in hand?
        self.styled = False      # rod with a colourful bar?
        self.slot_works = False  # slot frame ever detected?
        self.trace = trace.Trace(name)
        self.traced = False      # is a log section running?
        self.kept = self.looked = 0.0
        self.pending = 0.0       # until then the rod is still in the water (also after Alt+Tab)
        self.slot_blind = False  # slot frame not readable here
        self.last_said = ""
        self.keys_at = -100.0    # when Alt, the Windows key or Print Screen was last pressed
        self.seen_at = -100.0    # when Roblox was last certainly in front
        self.by_hand = ""        # reason if somebody stopped it themselves
        self.news = discord.News(self, discord_settings)
        self.waiting = []        # last pictures after the cast, in case nothing is detected

    def say(self, text):
        self.last_said = text
        self.tell(text)

    # --- window and screenshots --------------------------------------
    def window(self):
        """Content of the Roblox window (x, y, w, h), only when it is in front."""
        hwnd = user32.GetForegroundWindow()
        title = ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(hwnd, title, 64)
        if title.value != "Roblox":
            self.missing = "not in front", hwnd
            return None
        r, p = wintypes.RECT(), wintypes.POINT(0, 0)
        user32.GetClientRect(hwnd, ctypes.byref(r))
        user32.ClientToScreen(hwnd, ctypes.byref(p))
        now = time.perf_counter()
        if any([user32.GetAsyncKeyState(k) & 0x8001 for k in SYSTEM_KEYS]):        # 1: pressed briefly since the last look
            self.keys_at = now
        if now - self.keys_at < KEYS_REST:
            # Alt, Windows key or Print Screen: Alt+Tab, start menu, search or a screenshot is about to open. A click into
            # the game would close it right away.
            self.missing = "Alt or Windows key pressed", hwnd
            return None
        if r.right < 640 or r.bottom < 360:
            self.missing = "too small (%dx%d)" % (r.right, r.bottom), hwnd
            return None
        return p.x, p.y, r.right, r.bottom

    def check(self):
        if not self.running or self.quit:
            raise Paused
        win = self.window()
        if win is None:
            raise Paused
        self.win, self.seen_at = win, time.perf_counter()
        if self.trace.last.get("window") != win:
            self.trace.n["seen_window"] += 1
            self.trace.change("window", win, "WINDOW", place="%d,%d" % win[:2], size="%dx%d" % win[2:],
                              known=win[2:] in KNOWN or "%dx%d" % win[2:] in self.cfg.get("sizes", {}))
        if self.size != win[2:]:
            self.size = win[2:]
            self.slot_works = self.size in KNOWN
            spot = KNOWN.get(self.size) or PLACES.get(self.size) or self.cfg.get("sizes", {}).get("%dx%d" % self.size)
            self.reader = ReelReader(*self.size, *spot) if spot else None
            self.scale, self.place = spot or (1.0, 0.0)
            self.meter = CastMeter(*self.size)
            if self.size in KNOWN:           # otherwise the finder measures the text itself, it has its own scale
                self.shake.scales[self.size] = spot[0]

    def grab(self, box=None):
        x, y, w, h = self.win
        x0, y0, x1, y1 = box or (0, 0, w, h)
        self.marks.look((x0, y0, x1, y1))
        shot = self.sct.grab({"left": x + x0, "top": y + y0,
                              "width": x1 - x0, "height": y1 - y0})
        return np.frombuffer(shot.raw, np.uint8).reshape(shot.height, shot.width, 4)[..., :3]

    def click_check(self):
        """Did Windows accept the click?"""
        ok = self.mouse.probe()
        if ok is None:
            return
        self.trace.n["clicks"] += 1
        if not ok:
            self.trace.n["refused"] += 1
        self.trace.change("click", ok, "CLICK", accepted=ok)

    def game(self):
        """Does the Roblox window still exist? "closed", "frozen" or "open"."""
        hwnd = user32.FindWindowW(None, "Roblox")
        return "closed" if not hwnd else "frozen" if user32.IsHungAppWindow(hwnd) else "open"

    def no_window(self):
        """Record why nothing works right now."""
        why, hwnd = getattr(self, "missing", ("not in front", None))
        if self.trace.last.get("window") != why:
            self.trace.n["no_window"] += 1
            pid = wintypes.DWORD()
            if why == "not in front":         # only the other window in front, never Roblox itself
                user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
            front = os.path.basename(bg.image_of(pid.value)) if pid.value else ""
            self.trace.change("window", why, "WINDOW", roblox=why, front=front or "?",
                              roblox_open=bool(user32.FindWindowW(None, "Roblox")))

    def read_reel(self):
        t = time.perf_counter()
        self.strip = self.grab(self.reader.box)
        self.grab_time += time.perf_counter() - t
        r = self.reader.read(self.strip)
        self.red = None
        # The template matches exactly, or the reel bar is gone: then there are no chains
        known = self.reader.own and (self.reader.certain or self.reader.name in BANDS and not self.reader.strip)
        if self.chains and not self.chains.usual(r) and (self.chains.on or not known):
            was = self.chains.on
            if not was:
                self.chains.args = self.reader.args
            self.red = self.chains.read(t, self.chain_strip())
            if self.chains.on != was:
                self.trace.log("REELBAR", found="chains around the bar" if self.chains.on else "chains gone again")
            if self.red is not None:
                return self.red
        if not self.reader.own:
            # Fish beside the bar: if the bar is red, only that counts. Otherwise the empty reel bar or a slash is easily
            # mistaken for the bar.
            self.red = RedReader(*self.reader.args).read(self.strip, self.wide)
            if self.red is not None:
                return self.red
        if r is not None and r.left is not None and r.white and r.right - r.left > 0.05 and 0.01 < r.left and r.right < 0.99:
            self.widths = (self.widths + [r.right - r.left])[-25:]
            if len(self.widths) >= 5:
                self.wide = float(np.median(self.widths))
        return r

    def chain_strip(self):
        """The area for the chains. Rods with a template use a larger one."""
        a, b, box = *self.reader.box[:2], ReelReader(*self.reader.args).box
        if box[3] > self.reader.box[3]:
            return self.grab(box)
        return self.strip[box[1] - b:box[3] - b, box[0] - a:box[2] - a]

    def recenter(self, reach=40):
        """Find the exact height of the white bar. True = found and clearly readable, then the reader is in the right
        place. The reel bar slides in at the start: measured during that, it is off afterwards."""
        s = self.scale
        x0, y0, x1, y1 = ReelReader(*self.size, s, self.place).box
        y0, y1 = max(0, round(y0 - reach * s)), min(self.size[1], round(y1 + reach * s))
        row = white_row(self.grab((x0, y0, x1, y1)), s)
        if row is None:
            return False
        place = y0 + row + 0.5
        rd = ReelReader(*self.size, s, place)
        r = rd.read(self.grab(rd.box))
        if r is None or not r.sure:
            return False
        if abs(place - self.place) > 1.5 * s or self.reader.any:
            self.trace.log("REELBAR", found="height corrected", old=float(self.place), height=float(place))
        self.reader, self.place, self.styled = rd, place, False
        return True

    def fill(self):
        """Progress of the catch (0..1) or None. The display just reaches into the area of the reel bar at the bottom."""
        h, w = self.strip.shape[:2]
        if self.reader.own or h < self.reader.full_h:
            return None
        half = 0.268 * TRACK_W * self.scale
        return progress(self.strip[-max(1, round(2 * self.scale)):, max(0, round(w / 2 - half)):round(w / 2 + half)])

    def red_started(self):
        """The reeling is already running and the fish is beside the bar."""
        spot = (self.scale, self.place) if self.reader else PLACES.get(self.size)
        if not spot or self.profile in BANDS:            # these reel bars do not turn red, pink light on the floor only deceives
            return False
        rd, begin, seen, last = RedReader(*self.size, *spot), time.perf_counter(), 0, None
        while True:
            r = rd.read(self.grab(rd.box), self.wide)
            if r is None or last is not None and (abs(r.line - last.line) > 0.2 or abs(r.right - r.left - last.right + last.left) > 0.05):
                return False
            seen, last = seen + 1, r
            if seen >= 3 and time.perf_counter() - begin > 0.06:
                break
            self.check()
            time.sleep(0.01)
        self.scale, self.place = spot
        self.reader, self.styled, self.wide = ReelReader(*self.size, *spot), False, last.right - last.left
        self.widths = []
        self.trace.log("REELBAR", found="red bar", left=float(last.left), right=float(last.right), line=float(last.line))
        return True

    def sleep(self, sec):
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            self.check()
            time.sleep(0.01)

    # --- main loop ---------------------------------------------------
    def loop(self):
        with mss.MSS() as self.sct:
            while not self.quit:
                if self.running != self.traced:
                    self.traced = self.running
                    self.note_safely(self.trace_switch)
                try:
                    self.check()
                    if self.need_setup:
                        self.setup()
                    self.fish()
                except Paused:
                    self.mouse.hold(False)
                    if self.running:
                        self.note_safely(self.no_window)
                        self.say("Waiting for the Roblox window ...")
                    time.sleep(0.1)
                except mss.exception.ScreenShotError:
                    # Windows gives no picture right now (lock screen, graphics driver, second session disconnected)
                    self.mouse.hold(False)
                    now = time.perf_counter()
                    if now - self.dark_at > 60:
                        self.dark_since = now
                        self.trace.log("ERROR", kind="no picture", text="Windows gives no picture, trying again")
                    self.dark_at = now
                    self.say("Windows gives no picture right now. Still trying ...")
                    if now - self.dark_since > 30:
                        self.running = False
                        self.dark_at = -100.0
                        self.say("Stopped: Windows gives no picture of the game. Is Roblox still running? Then "
                                 "press F1.")
                    time.sleep(0.5)
                except Exception as e:
                    self.mouse.hold(False)
                    self.running = False
                    self.say(f"Error: {e}")
                    self.trace.n["errors"] += 1
                    where = traceback.extract_tb(e.__traceback__)[-3:]
                    self.trace.log("ERROR", kind=type(e).__name__, text=e,
                                   spot=" < ".join("%s:%d" % (f.name, f.lineno) for f in reversed(where)))
            self.mouse.hold(False)
            if self.traced:
                self.note_safely(self.trace.end)
            self.trace.flush()

    def trace_switch(self):
        # The fine Windows timer costs power and speed in the whole system: only while fishing
        (ctypes.windll.winmm.timeBeginPeriod if self.traced else ctypes.windll.winmm.timeEndPeriod)(1)
        if self.traced:
            for k in SYSTEM_KEYS:            # forget old key presses
                user32.GetAsyncKeyState(k)
            self.trace.begin(self.cfg)
            self.slow_reels = self.blind = self.rests = self.unseen = 0
            self.proven = False
            self.by_hand = ""
            self.news.begin()
        else:
            self.trace.log("MESSAGE", text=self.last_said)
            self.news.end(self.by_hand or self.last_said, self.by_hand == "F1")
            self.trace.end()

    def speed(self):
        """Speed mode on and the PC fast enough?"""
        on = bool(self.cfg["speed"]) and self.slow_reels < 3
        self.shake.quick = on
        return on

    def after_catch(self):
        """Pause until the next cast. Only short in speed mode, when the fish is certainly caught: after a dropout in the
        middle of reeling, a cast would interrupt the steering."""
        if not self.speed() or not self.fast:
            self.fast = False
            return self.cfg["cast_delay"]
        start = time.perf_counter()
        self.rest_mouse()                # use the waiting time, then the cast itself starts at once
        self.quick_catches += 1
        if self.slot_works and self.quick_catches % 8 == 0:      # check now and then whether it is still the same rod
            self.rod_in_hand()
        return max(0.0, self.pause - (time.perf_counter() - start))

    def learn_pause(self, ok):
        """How early does the game accept the next cast? If it works, a little earlier, otherwise later again and stay
        there."""
        if ok:
            self.early = 0
            self.pause = max(self.pause_min, self.pause - 0.15)
        else:
            self.early += 1              # too early several times in a row: larger steps
            self.pause = self.pause_min = min(2.4, self.pause + 0.15 * self.early)

    def note_safely(self, work):
        """An error while logging must never stop the fishing."""
        try:
            work()
        except Exception as e:
            self.trace.log("ERROR", kind=type(e).__name__, text="while logging")

    def setup(self):
        self.need_setup = False
        self.pending = 0.0

    def fish(self):
        """Runs until stopped. The screen decides the phase."""
        failed = 0
        next_cast = max(time.perf_counter() + 0.5, self.pending)     # do not reel the rod in after Alt+Tab
        last_try = last_shake = last_place = 0.0
        no_shake = 0.0               # ignore SHAKE until then (false match)
        self.waiting.clear()
        if self.reader:
            self.reader.reset()
        while True:
            self.check()
            # 1. Reeling always comes first
            if self.reel_started():
                self.waiting.clear()
                self.unseen += self.doubt
                self.doubt = False           # the cast without a meter was one after all
                if self.reel():
                    failed, self.pending = 0, 0.0
                    self.proven, self.blind, self.rests = True, 0, 0
                    self.need_rod, self.rod_ok, self.no_meter = False, True, 0      # whoever catches something has the rod in hand
                    next_cast = time.perf_counter() + self.after_catch()
                continue
            # 2. SHAKE
            now = time.perf_counter()
            look = self.cfg["auto_shake"] and now >= no_shake and now - last_shake > (self.LOOK if self.speed() else 0.2)
            if look:
                last_shake = now
                if not self.speed() or now - last_place > 1.0:
                    last_place = now
                    if self.recheck_place():
                        continue
            if look and self.shake_visible():
                self.waiting.clear()
                self.unseen += self.doubt
                self.doubt = False           # the cast without a meter was one after all
                if self.do_shake():
                    failed = 0
                    next_cast = time.perf_counter() + self.cfg["bite_timeout"]
                else:                # not a real button: continue with rod and cast
                    no_shake = time.perf_counter() + 15
                    next_cast = time.perf_counter()
                self.pending = next_cast
                continue
            now = time.perf_counter()
            # 3. Casting
            if self.cfg["auto_cast"] and now >= next_cast:
                if self.waiting:         # cast, then nothing detected the whole time
                    self.trace.n["timeouts"] += 1
                    self.trace.log("NOTHING", text="neither SHAKE nor reel bar detected after the cast")
                    if self.speed():         # maybe the bobber was not in the water: keep casting
                        self.power = min(self.cfg["cast_range"][0], self.power + 0.15)
                    for i, img in enumerate(self.waiting):
                        self.trace.picture("nothing_detected", img, 10)
                    self.waiting.clear()
                if failed >= self.cfg["max_failed_casts"] and self.proven:
                    # It worked before, so do not give up: without input Roblox kicks you after 20 minutes
                    failed = 0
                    pause = min(120, 30 * 2 ** self.rests)
                    self.rests += 1
                    next_cast = time.perf_counter() + pause
                    self.trace.log("PAUSE", seconds=pause, number=self.rests, text="several casts without a bite")
                    if self.rests <= 3:
                        self.trace.picture("no_bite", self.grab(), 12)
                    self.say("No bite. Next try in %d seconds ..." % pause)
                    last_try = now + pause - 1            # leave the message visible
                    continue
                if failed >= self.cfg["max_failed_casts"]:
                    self.running = False
                    guess = [t for t in self.trace.verdict() if "clicks" in t or "black" in t]
                    self.say("Stopped: " + (guess[0] if guess else
                                             "several casts without a bite. Is the rod on key 1?"))
                    raise Paused
                failed += 1
                if self.need_rod:
                    self.take_rod()
                fast, self.fast = self.fast, False
                ok = self.cast(fast)
                if self.doubt:               # really nothing came after it: it was too early
                    self.doubt = False
                    self.learn_pause(False)
                if fast and ok:
                    self.learn_pause(True)
                elif fast:
                    # Too early, or the game took the last click of the reeling as a cast. Then a SHAKE comes right away,
                    # and another click would reel the line back in: wait a moment.
                    self.doubt = True
                    next_cast = time.perf_counter() + 1.4
                    continue
                if ok:
                    self.rod_ok, self.no_meter = True, 0
                    wait = self.cfg["bite_timeout"]
                    if self.speed() and self.power < self.cfg["cast_range"][0]:
                        wait = min(12.0, wait)
                    next_cast = self.pending = time.perf_counter() + wait
                else:
                    # No cast meter. After a catch it was only too early:
                    # cast again. Otherwise key 1 has put the rod away.
                    self.no_meter += 1
                    if self.blind_cast() and self.no_meter == 1 and self.rod_ok:
                        # The meter is never visible here, but the casts count: do not reel in again right away
                        next_cast = self.pending = time.perf_counter() + 5.0
                        continue
                    if self.no_meter >= 3 and self.rod_in_hand():
                        # The rod is there, only the meter cannot be detected here: the cast counts. Clicking again would
                        # reel the line back in.
                        self.trace.log("CAST", text="meter not readable, waiting for the bite anyway")
                        self.no_meter = 0
                        next_cast = self.pending = time.perf_counter() + min(12.0, self.cfg["bite_timeout"])
                        continue
                    if self.proven and self.no_meter >= 2 and self.slot_works and not self.rod_in_hand() and not self.other_slot:
                        # Neither meter nor frame visible. Maybe the line is already in the water: wait instead of reeling it
                        # in again. The second time just one cast, in case the previous one reeled it in.
                        self.blind += 1
                        self.no_meter = 1
                        if self.blind <= 2:
                            self.trace.log("CAST", text="neither meter nor frame readable, waiting for the bite")
                            next_cast = self.pending = time.perf_counter() + min(12.0, self.cfg["bite_timeout"])
                        else:
                            self.need_rod, next_cast = True, time.perf_counter() + 0.3
                        continue
                    if self.slot_works:
                        # The game hides the slots while fishing: one missing frame means nothing yet
                        self.need_rod = not self.rod_in_hand() and (self.other_slot or self.no_meter >= 2)
                    elif not self.rod_ok or self.no_meter >= 3:
                        self.need_rod, self.no_meter = True, 0
                    next_cast = time.perf_counter() + 0.3
            elif now - last_try > 0.5:
                last_try = now
                self.say("Waiting for a bite / SHAKE ..." if not self.cfg["speed"] or self.speed() else
                         "PC too slow for speed mode, normal pace")
                self.keep_waiting(now)
            # Low load while nothing happens, but on time for the next cast
            time.sleep(max(0.002, min(0.03, next_cast - now)) if self.cfg["auto_cast"] else 0.03)

    def shake_visible(self):
        """0 = no SHAKE, 1 = button without marker, 2 = with blue marker"""
        img = self.grab()
        self.trace.n["views"] += 1
        dark = int(img[::60, ::60].max()) < 12
        self.trace.n["black"] += dark
        self.trace.change("picture", dark, "PICTURE_IS", black=dark, brightness=float(img[::60, ::60].mean()))
        state = self.shake.state(img)
        if state:
            self.mark_shake()
        self.trace.change("shake", state, "SHAKE", state=("gone", "button without marker", "marked")[state])
        return state

    def mark_shake(self):
        (x, y), s = self.shake.spot, self.shake.size
        self.marks.add("shake", ("ring", x, y, 82 * s, scan.RED), ("text", x + 92 * s, y, "SHAKE", scan.RED))

    def mark_reel(self, r, held):
        """Bar, fish and whether the button is held."""
        rd, m = self.reader, self.marks
        if not m.on or r is None:
            return
        scale = rd.args[2]
        n, y, d = 2 * getattr(rd, "track_w", TRACK_W / 2) * scale, self.place, 26 * scale
        x0 = self.size[0] / 2 - n / 2
        x = x0 + r.line * n
        shapes = [("line", x, y - 2.2 * d, x, y + 2.2 * d, scan.YELLOW), ("text", x + 8, y - 2.4 * d, "Fish", scan.YELLOW)]
        if r.left is not None:
            a, b = x0 + r.left * n, x0 + r.right * n
            color = scan.GREEN if r.left <= r.line <= r.right else scan.ORANGE
            shapes += [("box", a, y - d, b, y + d, color),
                       ("text", a, y + 1.6 * d, "Bar · " + ("holding" if held else "releasing"), color)]
        m.add("reel", *shapes)

    def mark_cast(self, meter, p):
        x, y, tall = (q * meter.f for q in meter.place)
        x, y = meter.box[0] + x, meter.box[1] + y
        a, b, c, d = x - 18 * meter.f, y - tall, x + 18 * meter.f, y
        self.marks.add("cast", ("box", a, b, c, d, scan.BLUE), ("text", c + 8, (b + d) / 2, "Power %d%%" % (100 * p), scan.BLUE))

    def mark_names(self):
        """Names of the areas the macro looks at on purpose."""
        rd, m, j = getattr(self, "reader", None), getattr(self, "meter", None), self.soul      # window thread, still empty at the start
        out = {}
        for thing, name in ((rd, "Reel bar"), (m, "Cast meter"), (j, "Minigame")):
            if thing is not None:
                out[thing.box] = name
        return out

    def keep_waiting(self, now):
        """Keep a picture every 2 s after the cast. It only goes to disk if nothing was detected until the end."""
        most = 8 if self.size[0] <= 1920 else 4          # save memory
        if self.rod_ok and now < self.pending and now - self.kept > 2 and len(self.waiting) < most and self.cfg["auto_cast"]:
            self.kept = now
            self.waiting.append(self.grab().copy())

    def reel_started(self):
        """Several clear pictures in a row, so that snow or text does not count as reeling."""
        if self.chosen_started():
            return True
        if self.red_started():
            return True
        if self.reader is None and not self.calibrate():
            return self.any_started()
        if self.reader.any:              # the next catch may be with a different rod
            self.reader = ReelReader(*self.size, self.scale, self.place)
        for _ in range(3):
            r = self.read_reel()
            if r is None or not r.sure:
                return self.styled_started(r) or self.any_started()
            time.sleep(0.012)
        self.styled = False
        return True

    def any_started(self):
        """Reel bar with colours or effects the normal reader does not know. Reel bar, fish and bar must be there for
        several pictures."""
        spot = (self.scale, self.place) if self.reader else None
        rd = None
        if spot:
            rd = self.pick_reader(spot)
            if rd is None:
                spot = None                      # not here: look in the whole picture
        if spot is None:
            now = time.perf_counter()
            if now - self.looked < 0.25:         # the search costs more, so not all the time
                return False
            self.looked = now
            full = self.grab()
            spot = locate_any(full)
            if spot is None:                     # very dark reel bar: only the template knows it
                w, h = self.size
                spot, rd = (w / 2560, 0.8565 * h), None
                if self.cfg.get("rod") != OTHER:
                    # do not grab another picture, otherwise every reeling starts later
                    rd = self.own_rod(spot, ((0, 0), full), [SOUL_ROD, *(n for n in BANDS if n not in NOT_ALONE)])
            else:
                rd = self.pick_reader(spot)
            if rd is None:
                return False
        begin, seen, last = time.perf_counter(), 0, None
        while True:
            r = rd.read(self.grab(rd.box))
            if r is None or r.left is None or last is not None and abs(r.line - last) > (0.01 if rd.loose else 0.2):
                return False
            seen, last = seen + 1, r.line
            if seen >= 4 and time.perf_counter() - begin > (0.4 if rd.loose else 0.15):
                break
            self.check()
            time.sleep(0.015)
        if rd.own:
            self.use_own(rd)
            return True
        self.reader, self.styled = rd, True
        self.scale, self.place = spot
        if self.recenter():
            return True                      # the normal white reel bar after all, just a little higher or lower
        self.profile = None
        self.trace.log("REELBAR", found=("bar in a frame" if isinstance(rd, InnerReader) else "special colours"), scale=float(spot[0]), height=float(spot[1]))
        return True

    def own_names(self):
        """Rods with a template that are searched for."""
        chosen = self.cfg.get("rod")
        if chosen == OTHER:
            return []
        # The selection is easily forgotten: the others get a turn too, but only afterwards
        return [chosen] * (chosen in PROFILES) + [n for n in PROFILES if n not in NOT_ALONE and n != chosen]

    def own_view(self, readers):
        """One single picture for all, every grab costs time."""
        a, b, c, d = zip(*(rd.box for rd in readers))
        box = min(a), min(b), max(c), max(d)
        return box[:2], self.grab(box)

    def own_rod(self, spot, view=None, names=None):
        """Reader of a rod with its own template, if it is visible at this spot."""
        chosen, names = self.cfg.get("rod"), names or self.own_names()
        # at the start everything is in the middle, that is quick
        readers = [own_reader(*self.size, *spot, name, name not in (chosen, self.profile)) for name in names]
        if not readers:
            return None
        if view is None:
            view = self.own_view(readers)
        (x0, y0), full = view
        cut = {}                         # scale the same areas only once
        for rd in readers:
            a, b, c, d = rd.box
            img = cut.setdefault(rd.box, full[b - y0:d - y0, a - x0:c - x0])
            r = rd.read(img)
            if r is not None and r.left is not None:
                return rd if hasattr(rd, "SETTLE") else rd.level(img)
        return None

    def chosen_started(self):
        """If a rod with a template is selected, look only for it first. It is at almost the same height at every window
        size, so nothing has to be searched before."""
        if self.cfg.get("rod") not in PROFILES:
            return False
        w, h = self.size
        for spot in dict.fromkeys(((self.scale, self.place) if self.reader else (w / 2560, 0.8565 * h), (w / 2560, 0.8565 * h))):
            rd = self.own_rod(spot, names=[self.cfg["rod"]])
            if rd is None:
                continue
            begin, seen = time.perf_counter(), 0
            while True:
                r = rd.read(self.grab(rd.box))
                if r is None or r.left is None or rd.lost_bar or rd.lost_tip:
                    break
                seen += 1
                if seen >= 3 and time.perf_counter() - begin > 0.04:
                    self.use_own(rd)
                    return True
                self.check()
                time.sleep(0.012)
        return False

    def use_own(self, rd):
        self.reader, self.styled, self.profile = rd, True, rd.name
        self.scale, self.place = rd.args[2:4]
        self.trace.log("REELBAR", found=rd.name, scale=float(self.scale), height=float(self.place))

    def pick_reader(self, spot):
        """The reader that sees fish and bar at this spot, or None."""
        inner = InnerReader(*self.size, *spot)
        (x0, y0), full = view = self.own_view([inner, *(own_reader(*self.size, *spot, n) for n in self.own_names())])
        rd = self.own_rod(spot, view)
        if rd is not None:
            return rd
        known = self.framed or self.rods.now and self.rods.now["framed"]
        tries = [inner]
        if known:                            # we know this rod: also works in the middle of reeling
            tries.append(InnerReader(*self.size, *spot, known))
        tries.append(AnyReader(*self.size, *spot))
        a, b, c, d = inner.box
        img = full[b - y0:d - y0, a - x0:c - x0]
        for rd in tries:
            r = rd.read(img)
            if r is not None and r.left is not None:
                return rd
        return None

    def recheck_place(self):
        """Colourful reel bar a few pixels beside the remembered spot? Then move the reader there."""
        spot = self.reader and not self.reader.any and locate_styled(self.grab())
        if not spot or abs(spot[1] - self.place) > 15:
            return False
        if abs(spot[1] - self.place) < 1.5 and abs(spot[0] / self.scale - 1) < 0.01:
            return False
        self.scale, self.place = spot
        self.reader = ReelReader(*self.size, *spot)
        return True

    def styled_started(self, r):
        """Rod with a colourful bar: fish and bar must be there for several pictures, otherwise it could be chance. The
        width may grow."""
        # Reeling always starts in the middle, look more closely anywhere else
        middle = r is not None and abs(r.line - 0.5) < 0.03
        first, end = None, time.perf_counter() + (0.14 if middle else 0.35)
        while r is not None and r.styled:
            first = first or r
            # The bar may already be moving: only jumps between two
            # measurements are suspicious
            if abs(r.center - first.center) > 0.15 or abs(r.line - first.line) > 0.15:
                break
            first = r
            if time.perf_counter() >= end:
                self.styled = True
                return True
            self.check()
            time.sleep(0.02)
            self.reader.reset()          # measure the width again every time
            r = self.read_reel()
            tries = 0
            while (r is None or not r.styled) and self.reader.strip and tries < 8:
                tries += 1               # reel bar is there, only this picture is unreadable
                self.check()
                time.sleep(0.01)
                self.reader.reset()
                r = self.read_reel()
        self.reader.reset()
        return False

    def calibrate(self):
        """New window size: search for the reel bar once and remember it."""
        img = self.grab()
        find = locate_reel
        first = find(img)
        if first is None:
            find = locate_styled
            first = find(img)
        if first is None:
            return False
        time.sleep(0.15)             # the reel bar is still sliding in at the start
        spot = find(self.grab())
        if spot is None or abs(spot[1] - first[1]) > 2 or spot[0] != first[0]:
            return False
        self.reader = ReelReader(*self.size, *spot)
        self.scale, self.place = spot
        self.cfg.setdefault("sizes", {})["%dx%d" % self.size] = list(spot)
        save_config({"sizes": self.cfg["sizes"]})
        self.trace.log("REELBAR", found="new window size", kind=find.__name__, scale=float(spot[0]),
                       height=float(spot[1]))
        return True

    def do_shake(self):
        """Click SHAKE until the reeling starts or no SHAKE comes any more. False = clicks have no effect, so probably a
        false match."""
        self.say("SHAKE")
        self.trace.n["shakes"] += 1
        begin = last = time.perf_counter()
        before, seen_at = None, 0.0  # spot in the last picture with a button
        hit, hit_at, same = None, 0.0, 0
        quick = self.speed()
        while True:
            self.check()
            if self.reel_started():
                self.rest_mouse()
                return True
            state, spot = self.shake_visible(), self.shake.spot
            now = time.perf_counter()
            if now - begin > 60:
                return False
            if state:
                last = now
                near = 14 * self.shake.size
                # See it twice at the same spot before the first click: a click beside it reels the rod in
                sure = hit is not None or before is not None and math.dist(before, spot) < near and now - seen_at < 0.8
                if not sure and self.speed():
                    sure = self.still_there(spot)
                again = hit is not None and math.dist(hit, spot) < near
                if sure and (not again or now - hit_at > (0.1 if quick and same < 2 else 0.18)):
                    same = same + 1 if again else 0
                    if same >= 12:
                        self.trace.log("SHAKE", text="clicks have no effect", place="%d,%d" % spot)
                        self.trace.picture("shake", self.grab(), 3)
                        return False
                    # If a quick click had no effect, do the next one calmly
                    self.click(spot[0], spot[1] + 36 * self.shake.size, quick and not again)
                    hit, hit_at = spot, time.perf_counter()
                before, seen_at = spot, now
            else:
                if now - last > 0.25:
                    same = 0
                if now - last > 1.0:
                    return True
            time.sleep(0.002 if quick else 0.01)

    def still_there(self, spot):
        """Second look only at the spot of the button, much faster than the whole picture again."""
        s, (w, h) = self.shake.size, self.size
        d = 90 * s
        box = (max(0, round(spot[0] - d)), max(0, round(spot[1] - d)), min(w, round(spot[0] + d)), min(h, round(spot[1] + d)))
        x, y, score = self.shake.find_text(self.grab(box), s)
        return score >= 0.6 and math.dist((box[0] + x, box[1] + y), spot) < 14 * s

    def click(self, x, y, quick=False):
        """Click the button in the game. A little below the text so that the mouse pointer does not cover it."""
        self.mouse.hold(False)
        self.mouse.move(self.win[0] + x, self.win[1] + y)
        time.sleep(0.012 if quick else 0.03)             # Roblox must see the mouse over the button first
        self.trace.n["shake_clicks"] += 1
        self.mouse.hold(True)
        try:
            time.sleep(0.02 if quick else 0.04)
            self.click_check()
        finally:
            self.mouse.hold(False)

    def rest_mouse(self):
        """Move the mouse to where it covers nothing and hits no button."""
        x, y, w, h = self.win
        self.mouse.move(x + w * 0.57, y + h * 0.28)

    def rod_in_hand(self):
        """White frame around the slot of the rod?"""
        img = self.grab()
        slot = selected_slot(img)
        if slot and (slot[0] is None or str(slot[0]) == self.cfg["rod_key"]):
            self.note_safely(lambda: self.know_rod(img, slot))
        self.trace.change("slot", slot and slot[0], "SLOT", framed="none detected" if slot is None else slot[0] or "yes")
        self.other_slot = slot is not None and slot[0] is not None and str(slot[0]) != self.cfg["rod_key"]
        if slot is None:
            return False
        if slot[1] is not None:
            _, x, y, n = slot
            self.marks.add("slot", ("box", x, y, x + n, y + n, scan.BLUE), ("text", x, y - 14, "in hand", scan.BLUE), keep=1.0)
        self.slot_works = True       # frame can be detected at this size
        return slot[0] is None or str(slot[0]) == self.cfg["rod_key"]

    def know_rod(self, img, slot):
        """Recognise the rod by its name in the slot and load what was learned about it."""
        if self.rods.look(img, slot):
            rod = self.rods.now
            self.framed = self.wide = None
            self.widths = []
            self.ctrl.accel = rod["pace"] or Controller().accel
            self.trace.log("ROD", known=bool(rod["fish"]), fish=rod["fish"], pace=float(self.ctrl.accel),
                           framed=bool(rod["framed"]))

    def take_rod(self):
        """Take the rod and check the slot frame to see whether it worked."""
        self.need_rod = self.rod_ok = False
        if not self.cfg["rod_key"]:
            return
        self.say("Equipping rod ...")
        for press in range(4):
            if self.rod_in_hand():   # already there: pressing would put it away
                self.rod_ok = True
                self.sleep(0.4)
                return
            press_key(self.cfg["rod_key"])
            self.trace.log("KEY", key=self.cfg["rod_key"], text="take rod")
            end = time.perf_counter() + 0.9
            while time.perf_counter() < end and not self.rod_in_hand():
                self.sleep(0.05)
            if self.blind > 2:               # cannot see whether it worked: press once, then cast first
                self.blind = self.no_meter = 0
                return
            if not self.slot_works and (self.slot_blind or press == 2):
                # Frame not readable: the cast meter decides. Press three times the first time (on, off, on):
                # if the rod was already in hand, the frame shows at the second press.
                self.slot_blind = True
                return

    def cast_goal(self):
        """How full the meter should get: sometimes perfect, sometimes in the middle. In speed mode as short as still
        works safely."""
        if self.speed():
            return self.power
        if self.cfg["cast_random"] and random.random() >= self.cfg["cast_perfect"]:
            return random.uniform(*self.cfg["cast_range"])
        return self.cfg["cast_release"]

    def blind_cast(self):
        """In speed mode release by time if the meter was not visible several times and something still bit."""
        return self.unseen >= 2 and self.speed()

    def cast(self, ready=False):
        """Hold left until the meter reaches the wanted power. True = the cast meter was visible."""
        goal = self.cast_goal()
        self.say(f"Casting ({100 * goal:.0f}%) ...")
        if not ready:                # otherwise already done in the pause after the catch
            self.rest_mouse()
            if self.slot_works:
                self.rod_in_hand()   # maybe there is a different rod in the slot now
            time.sleep(0.05)
        # Without sight do not wait until the top: the meter appears after about 0.1 s, then it fills about twice per second
        blind = 0.12 + goal / 2 if self.blind_cast() else None
        meter = self.meter
        meter.prepare(self.grab(meter.box))
        self.mouse.hold(True)
        start, hist = time.perf_counter(), None
        end, looks, img = "", 0, None
        peak = grown = 0.0
        try:
            while True:
                self.check()
                if self.meter is not meter:
                    raise Paused                 # window size changed: cast again afterwards
                # For quick casts look first where the meter was last time
                part = meter.strip() if ready and not self.unseen and looks % 4 != 3 else None
                view = self.grab(part or meter.box)
                t = time.perf_counter() - start
                hist = meter.follow(view, t, part is not None)
                looks += 1
                if ready and not hist and looks % 4 == 0:
                    r = self.read_reel() if self.reader and not self.reader.any else None
                    if r is not None and r.sure:
                        end = "reeling still running"
                        break
                self.click_check()
                if img is None and not hist and t > (0.3 if ready else 0.45):
                    img = self.grab().copy()          # no meter yet: picture for the log
                if hist:
                    p = hist[-1][1]
                    self.mark_cast(meter, p)
                    if p > peak + 0.01:
                        peak, grown = p, t
                    if p < peak - 0.04 or t - grown > 0.4:
                        end = "meter falls or stands still"
                        break
                    if t - self.meter.last > 0.2:
                        end = "meter disappeared"
                        break
                    t0, p0 = hist[-6:][0]
                    rate = (p - p0) / max(1e-3, hist[-1][0] - t0)
                    if p + rate * (t - hist[-1][0] + self.cfg["latency"]) >= goal:
                        end = "goal reached"
                        break
                if blind and not hist and t >= blind:
                    end = "released by time"
                    break
                if t > (10.0 if hist else 0.4 if ready and looks >= 12 else 0.7 if looks >= 14 else 1.0):
                    end = "no meter detected" if not hist else "too long"
                    break
                time.sleep(0.003)
        finally:
            self.mouse.hold(False)
        # Only a growing meter counts, not a random white spot
        ok = bool(hist) and (self.meter.certain or peak - hist[0][1] > 0.05)
        if ok and end != "goal reached" and peak < 0.6 and not self.meter.certain:
            ok, end = False, end + ", not a real meter"       # a real one fills to the top
        if ok and end != "goal reached" and self.slot_works and not self.meter.certain and not self.rod_in_hand():
            self.sleep(0.5)              # the frame disappears for a moment while casting
            if not self.rod_in_hand():
                ok, end = False, "rod not in hand"
        if ok:
            self.unseen = 0
        self.trace.n["casts"] += 1
        self.trace.n["meter"] += ok
        self.trace.log("CAST", ok=ok, goal=goal, reached=peak, duration=time.perf_counter() - start, frames=looks, end=end,
                       click=self.mouse.landed)
        if not ok:
            self.trace.picture("cast", img, 3)
        self.kept = time.perf_counter()
        return ok

    def play(self, t, r):
        """Minigame of the rod: what the bar should hit besides the fish."""
        name = self.reader.name if self.reader.own else self.cfg.get("rod")
        if name not in GAMES:
            self.ctrl.goals = []
            return
        g = self.game
        if g is None or g.args != self.reader.args or not isinstance(g, GAMES[name]):
            g = self.game = GAMES[name](*self.reader.args)
        if self.pressed and t - self.pressed[0] > 0.03:
            self.release()
        self.ctrl.goals = goals = g.look(t, self.grab, self.reader, self.game_cost)
        self.game_cost += 0.1 * (time.perf_counter() - t - self.game_cost)
        if name == METEOR:
            if g.press(t, r):
                self.mouse.strike(True, True)
                self.pressed = t, True
                self.trace.log("MINIGAME", what="Meteor", pressed=True, left_s=round(g.impact - t, 3),
                               glowed=g.bright is not None)
            if g.note:
                self.trace.log("MINIGAME", what="Meteor", **g.note)
                g.note = None
        self.goals_seen(t, goals, r)
        if self.marks.on and goals:
            scale, d = self.scale, 26 * self.scale
            shapes = []
            for q in goals[:4]:
                x = self.size[0] / 2 + (q.x - 0.5) * TRACK_W * scale
                shapes += [("line", x, self.place - 5 * d, x, self.place + d, scan.PINK), ("text", x + 8, self.place - 5 * d, q.name, scan.PINK)]
            self.marks.add("game", *shapes)

    def goals_seen(self, t, goals, r):
        """For the log: was the bar in the right place when the goal arrived?"""
        self.told = [p for p in self.told if t - p[0] < 0.6]
        for q in goals:
            if q.when - t < 0.02 and r is not None and r.left is not None and all(abs(q.x - p[1]) > 0.05 for p in self.told):
                self.told.append((t, q.x))
                self.goal_count[1] += 1
                self.goal_count[0] += r.left <= q.x <= r.right

    def judge(self):
        """Minigame of the Blackfairy Rod: press when the line is in the middle of the knife."""
        t, j = time.perf_counter(), self.soul
        if self.pressed and t - self.pressed[0] > 0.06:
            self.release()
        if j is None or j.args != self.reader.args:
            j = self.soul = Judgement(*self.reader.args)
        if t > self.calm:
            self.reader.shaken(False)
        if j.path and t - j.seen > 0.3:                  # knife is gone
            self.judged(j)
            j.reset()
        if not j.path and t - j.looked < 0.06:           # looking costs time
            return
        j.looked = t
        there = j.read(t, self.grab(j.box))
        if there:
            a, b, c, d = j.box
            x = (a + c) / 2 + (j.path[-1][1] * 2 * j.args[2] if j.path else 0)
            self.marks.add("soul", ("box", *j.box, scan.PINK), ("line", x, b, x, d, scan.PINK),
                           ("text", a, b - 14, "Knife" + (": pressed" if j.hit else ""), scan.PINK))
        if not there or j.done is not None:
            return
        due = j.due()
        if due is None:
            return
        wait = due + self.soul_lag - self.cfg["latency"] - max(0.0, self.ctrl.frame - 1 / 60) - time.perf_counter()
        if wait > 0.025:
            return                                       # measure again more exactly later
        if wait < -0.03:
            j.done = t                                   # too late: pressing beside it hurts more than not pressing at all
            self.trace.log("MINIGAME", pressed=False, too_late=-wait)
            return
        time.sleep(max(0.0, wait))
        self.mouse.strike(True, self.soul_right)
        j.done, j.hit = time.perf_counter(), True
        self.calm = j.done + 4.5                         # the fish stands still for this long after a hit
        self.pressed = j.done, self.soul_right
        self.reader.shaken(True)
        self.trace.log("MINIGAME", pressed=True, key="right" if self.soul_right else "space", pace=j.speed,
                       readings=len(j.path), offset=self.soul_lag)

    def judged(self, j):
        """Learn from where the line stopped."""
        x = j.result() if j.hit else None
        self.trace.log("MINIGAME", knife="gone", pressed=j.hit, seen=len(j.path),
                       line=x if isinstance(x, str) else "?" if x is None else "%.0f" % x)
        if x == "on":
            self.soul_right = not self.soul_right
        elif x is not None and 4 < abs(x) < 60:
            self.soul_lag = min(0.08, max(-0.08, self.soul_lag - 0.6 * x / j.speed))

    def release(self):
        if self.pressed:
            self.mouse.strike(False, self.pressed[1])
            self.pressed = None

    def reel(self):
        """Steers while reel bar and fish are visible - without a time limit. True = there really was a reeling (not a
        false match of one frame)."""
        c = self.ctrl
        c.reset()
        # Colourful bar: stay in the middle if possible, the green zone is there
        c.HEDGE = 0.1 if self.styled else Controller.HEDGE
        start = last = bar_seen = time.perf_counter()
        said = inside = total = 0
        lost = start                         # since when the bar is no longer readable
        blind = barless = flips = 0          # for the log
        held, strips, kept, end = False, [], 0.0, "reel bar gone"
        reds, self.grab_time = 0, 0.0
        self.game, self.goal_count, self.told, self.game_cost = None, [0, 0], [], 0.0
        self.chains = ChainReader(*self.reader.args)
        fill = looked = checked = 0.0        # progress of the catch, when last checked
        tried = 0.0                          # when last looked for a rod with a template
        out = []                             # pictures while the fish is beside the bar
        self.trace.log("REELBAR", found="reeling starts", colourful=self.styled, scale=float(self.scale),
                       height=float(self.place))
        line, fresh = 0.5, start
        keep, away = Keeper(isinstance(self.reader, InnerReader)), 0.0           # against slashes and other effects in front of the reel bar
        try:
            while True:
                self.check()
                t = time.perf_counter()
                r = raw = self.read_reel()
                if self.reader.own and self.reader.name == SOUL_ROD:
                    self.judge()
                else:
                    self.play(t, r)
                if self.red is not None:
                    reds += 1
                elif not self.reader.own:
                    if reds >= 3 and r is not None and r.left is not None:      # what was before no longer counts
                        keep, reds = Keeper(isinstance(self.reader, InnerReader)), 0
                    r = keep.fix(t, self.strip, raw)
                if raw is r:
                    away = t
                elif r is not None and t - away > 0.5:
                    self.reader.reset()      # the reader is stuck to something wrong: start over
                    away = t
                self.click_check()
                if self.reader.own and getattr(self.reader, "SETTLE", 0) <= t - start < 1.5 and t - tried > 0.1 and r is not None:
                    tried = t                # while the reel bar still slides in, the height moves along
                    rd = self.reader.level(self.strip)
                    if rd is not self.reader:
                        r2 = rd.read(self.grab(rd.box))
                        if r2 is not None and r2.left is not None:
                            self.use_own(rd)
                            r = r2
                if not self.reader.own and t - start < 1.2 and t - tried > 0.1 and not (r is not None and r.white):
                    tried = t                # while sliding in, the template may not have been recognisable yet
                    rd = self.own_rod((self.scale, self.place))
                    if rd is not None:
                        self.use_own(rd)
                        c.HEDGE = 0.1
                        last = t
                        continue
                if t - looked > 0.15 and raw is not None and raw.left is not None:
                    looked = t
                    p = self.fill()
                    fill = p or fill          # 0 usually means: display already gone
                own_place = not self.reader.any and r is not None and r.white and \
                    abs(self.reader.cy - self.reader.half) > 3       # bar is not in the middle of the area
                if t - checked > 0.25 and (own_place or self.reader.any and not self.reader.own
                                           and white_row(self.strip, self.scale) is not None):
                    checked = t
                    self.recenter()
                if t - kept > 1.0:
                    kept = t                 # remember the strip of the reel bar every second, the last four
                    strips = strips[-3:] + [self.grab(self.reader.box).copy()]
                if r is not None and r.left is not None:
                    lost = t if keep.real or self.red is not None else lost
                elif not self.reader.any and t - lost > 0.12:
                    new = AnyReader(*self.size, self.scale, self.place)
                    r2 = new.read(self.grab(new.box))
                    if r2 is not None and r2.left is not None:
                        self.reader, r, self.styled, bar_seen = new, r2, True, t
                        self.trace.log("REELBAR", found="switched to special colours")
                if r is None:
                    blind += 1
                    if self.styled and self.reader.strip and t - last < 1.5:
                        # Reel bar still there, only the fish is covered for a moment
                        self.mouse.hold(c.update(t, line, None, None))
                        time.sleep(0.01)
                        continue
                    # Bridge short dropouts, otherwise the reeling is over
                    if t - last > 0.1 and t - checked > 0.07 and not self.reader.own:
                        checked = t
                        if self.recenter():      # still there, just at a different spot
                            keep, last = Keeper(), t
                            continue
                    if t - last > 0.05 and t - last < 1.5 and total >= 10 and not self.reader.own:
                        row = white_row(self.strip, self.scale)
                        if row is not None and abs(row - self.strip.shape[0] / 2) < 20 * self.scale:
                            # The white bar is still there, only the fish is covered: continue as before
                            self.mouse.hold(c.update(t, line, None, None))
                            time.sleep(0.005)
                            continue
                    if t - last > (0.12 if fill >= 0.88 and self.speed() else 0.3):
                        break
                    if t - last > 0.08:      # do not keep holding: after the catch that would already be the next cast
                        self.mouse.hold(False)
                    time.sleep(0.002)
                    continue
                if r.left is not None:
                    bar_seen = t
                elif t - bar_seen > (5.0 if self.styled else 0.6):
                    end = "fish without bar"
                    break                 # no reeling
                elif self.styled and t - bar_seen > 0.3 and t - fresh > 0.1:
                    fresh = t             # bar lost: search again without prior knowledge
                    new = self.reader.fresh()
                    r2 = new.read(self.grab(new.box))
                    if r2 is not None and r2.styled:
                        self.reader, r = new, r2
                last, line = t, r.line
                total += 1
                barless += r.left is None
                if r.left is not None and r.left <= r.line <= r.right:
                    inside += 1
                elif len(out) < 4 and (not out or t - out[-1][0] > 0.4):
                    out.append((t, self.strip.copy()))
                want = c.update(t, r.line, r.left, r.right)
                flips += want != held
                held = want
                self.mouse.hold(want)
                self.mark_reel(r, want)
                if t - said > 0.3:
                    said = t
                    self.say(f"Reeling {t - start:.1f}s - fish in the bar: "
                             f"{100 * inside // total}%")
                time.sleep(max(0.001, 0.01 - (time.perf_counter() - t)))
        finally:
            self.mouse.hold(False)
            self.release()
            self.chains = self.soul = self.game = None
            c.goals = []
            if self.goal_count[1]:
                self.trace.log("MINIGAME", goals=self.goal_count[1], hit=self.goal_count[0])
            self.framed = getattr(self.reader, "known", None) or self.framed      # even if Alt+Tab comes in between
            good = total >= 3 and last - start > 1.5 and inside > 0.5 * total
            self.trace.log("REELING", seconds=last - start, frames=total, per_second=total / max(0.01, last - start),
                           in_bar="%d%%" % (100 * inside // max(1, total)), no_bar=barless, unreadable=blind,
                           click_changes=flips, covered=keep.saved, end=end,
                           grab_ms=1000 * self.grab_time / max(1, total + blind), progress=float(fill))
            if total >= 3:
                self.trace.n["reels"] += 1
                self.trace.n["good_reels"] += good
            if not good and strips and total >= 3:
                wide = min(s.shape[1] for s in strips)
                self.trace.picture("reelbar", np.vstack([s[:, :wide] for s in strips]), 6)
            elif good and out and inside < 0.85 * total:
                wide, high = min(s.shape[1] for _, s in out), min(s.shape[0] for _, s in out)
                strips = [s[:high, :wide] for _, s in out]
                self.trace.picture("close", np.vstack(strips), 6)
        self.fast = good and fill >= 0.75
        if good:
            self.slow_reels = self.slow_reels + 1 if total / max(0.01, last - start) < self.enough else 0
            if self.cfg["speed"] and self.slow_reels == 3:
                self.trace.log("MESSAGE", text="PC too slow for speed mode, normal pace")
        if total >= 3:
            self.news.reel(good, last - start, strips, fill)
        if good:
            self.note_safely(lambda: self.rods.learned(c.accel, getattr(self.reader, "known", None)))
        self.reader.reset()
        if total < 3:
            return False
        self.caught += 1
        self.say(f"Reel no. {self.caught} done ({last - start:.1f}s)")
        return True


def save_shot(bot, status):
    """Raw picture without markings, so that it can be measured. Returns the message."""
    win = bot.window()
    if win is None:
        return "Diagnostic picture: Roblox must be in front"
    x, y, w, h = win
    with mss.MSS() as sct:
        s = sct.grab({"left": x, "top": y, "width": w, "height": h})
    img = np.frombuffer(s.raw, np.uint8).reshape(s.height, s.width, 4)[..., :3].copy()
    note = (f"window={w}x{h} reelbar={locate_reel(img)} "
            f"known={bot.cfg.get('sizes')} shake={bot.shake.state(img)} "
            f"slot={selected_slot(img)} status={status}")
    path = DATA / time.strftime("diagnosis_%H%M%S.png")
    ok, buf = cv2.imencode(".png", img)
    path.write_bytes(buf.tobytes())
    path.with_suffix(".txt").write_text(note, encoding="utf-8")
    return f"Diagnostic picture saved: {path.name} (find it under Files)"


class Hidden:
    """The macro in the second session: no window, no keys, controlled by bg.Worker."""

    def __init__(self):
        self.cfg = load_config()
        self.text = ""
        self.bot = Bot(self.cfg, self.say, "background")
        self.halt = threading.Event()
        threading.Thread(target=self.bot.loop, daemon=True).start()

    def say(self, text):
        self.text = text

    def running(self):
        return self.bot.running

    def phase(self):
        return self.text

    def start(self):
        self.cfg.clear()                 # the switches may have changed
        self.cfg.update(load_config())
        self.bot.need_rod = self.bot.need_setup = True
        self.say("Started")
        self.bot.running = True

    def stop(self, why):
        self.halt.set()
        self.bot.by_hand = "F1" if why in ("Stop in the main window", "Background mode switched off") else why
        self.bot.running = False
        self.say(why)

    def screenshot(self):
        self.say(save_shot(self.bot, self.text))

    find_roblox = staticmethod(bg.game_window)
    focus = staticmethod(bg.focus)

    def launch_roblox(self):
        """Open Fisch. The player walks to the fishing spot, so never True."""
        self.halt.clear()
        uri = bg.launch_uri(load_config().get("bg_link"))
        for _ in range(3):
            bg.open_game(uri)
            seen, since, end = None, time.time(), time.time() + 150
            while time.time() < end:
                if self.halt.wait(1):
                    return "stopped"
                hwnd = bg.game_window()
                if hwnd != seen:
                    seen, since, had = hwnd, time.time(), seen
                    if had and not hwnd:
                        end = min(end, time.time() + 12)   # closed again: open it once more right away
                    elif hwnd:
                        end = max(end, time.time() + 60)
                elif hwnd and time.time() - since >= 8 and not user32.IsHungAppWindow(hwnd):
                    return "open"
            bg.log("WARN roblox_not_there action=retry")
        return False

    def close_roblox(self):
        subprocess.run(["taskkill", "/im", "RobloxPlayerBeta.exe", "/fi",
                        "SESSION eq %s" % bg.session_of(os.getpid())],
                       capture_output=True, creationflags=bg.NO_WINDOW)
        end = time.time() + 6            # only sign out when Roblox is really closed
        while bg.game_window() and time.time() < end:
            time.sleep(0.3)
        time.sleep(1.0)


class App:
    def __init__(self):
        self.cfg = load_config()
        self.text = "Ready. Open Roblox, then press F1."
        self.bot = Bot(self.cfg, self.say)
        self.outer = bg.Outer(load_config)
        bg.release_autostart(older_than=bg.AUTORUN_HOLD_S * 2)   # in case the PC went off in the middle
        self.bg_state = {}
        self.bg_seen = 0.0
        self.reporting = False
        self.scan, self.scan_turn = None, 0      # window for the scan view, only when it is needed
        self.setting = False             # setup or reset is running right now
        self.ui = ui.Window("Benz Fisch Macro", RES / "Fish_Macro.ico")
        self.root = self.ui.root
        self.build()
        if self.cfg["scan"]:
            self.overlay()                       # now, while Roblox does not have to be in front yet
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.ui.on_close = self.close
        self.ui.show()
        self.closed = False
        self.keys = {VK_F1: False, VK_F7: False, VK_F8: False}
        self.thread = threading.Thread(target=self.bot.loop, daemon=True)
        self.thread.start()
        self.was_running = False
        self.next = None
        self.beat = time.monotonic()
        threading.Thread(target=self.watch, daemon=True).start()
        self.pulse()
        self.tick()

    def build(self):
        """Content of the window. Sizes as in the design (1402 x 1122)."""
        w, b = self.ui, self.ui.board
        body = ("body",)                 # moves down when the status line has several lines
        w.status_ui()
        b.button("start", 352, 178, 699, 85, "Start (F1)", self.toggle, "play", primary=True, tags=body)

        def card(y, h, title):
            b.shape(31, y, 1341, h, 16, ui.CARD, ui.LINE, tags=body)
            b.shape(59, y + 17, 8, 35, 4, ui.ACCENT, tags=body)
            b.text(84, y + 34, title, "head", tags=body)
        card(283, 316, "Rod settings")
        self.rod = tk.StringVar(self.root, value=self.cfg["rod"] if self.cfg["rod"] in CHOICES else AUTO)
        b.text(850, 325, "Rod", tags=body)
        b.button("discord", 575, 296, 240, 58, "Discord", self.discord_setup, tags=body)
        w.choice("rod", 955, 296, 388, 58, self.rod, CHOICES, self.choose_rod, body)
        self.vars = {}
        for key, y, label, sub in (("auto_cast", 380, "Auto cast", None),
                                   ("cast_random", 458, "Random cast", "Perfect or middle"),
                                   ("auto_shake", 545, "Auto shake", "Clicks with the mouse")):
            v = self.vars[key] = tk.BooleanVar(self.root, value=self.cfg[key])
            b.toggle(key, 86, y, v, self.save, label, sub, body)
        v = self.vars["speed"] = tk.BooleanVar(self.root, value=self.cfg["speed"])
        b.toggle("speed", 760, 545, v, self.speed_switch, "Speed mode", "Only for good PCs", body)
        v = self.vars["scan"] = tk.BooleanVar(self.root, value=self.cfg["scan"])
        b.toggle("scan", 760, 458, v, self.scan_switch, "Scan view", "Shows in the game what is detected", body)
        b.line(75, 1335, 416, tags=body)
        b.line(75, 1335, 503, tags=body)

        card(621, 384, "Background mode")
        self.bg_on = tk.BooleanVar(self.root, value=self.cfg["bg_on"])
        b.toggle("bg_on", 86, 727, self.bg_on, self.background_switch, "Fish in the background",
                 "Roblox runs in its own window", body)
        b.line(60, 1343, 777, tags=body)
        b.button("setup", 60, 801, 633, 75, "Set up everything", self.background_setup, "gear", tags=body)
        b.button("reset", 714, 801, 629, 75, "Reset", self.background_reset, "reset", tags=body)
        b.text(62, 939, "Resolution", tags=body)
        self.bg_size = tk.StringVar(self.root, value="%dx%d" % bg.size_of(self.cfg))
        w.choice("size", 233, 904, 321, 71, self.bg_size, bg.SIZES, self.background_size, body)
        b.button("show", 583, 904, 331, 71, "Show window", self.background_show, "screen", tags=body)
        b.button("password", 938, 904, 405, 71, "Windows password", self.background_password, "lock", tags=body)

        b.line(0, ui.W, 1030, tags=body)
        x = 37
        for key, label, action in (("F1", "Start/Stop", self.toggle), ("F7", "Report", lambda: self.report(True)),
                                   ("F8", "Exit", self.close)):
            t = (*body, "key_" + key)
            b.shape(x, 1049, 58, 42, 8, ui.BACK, ui.ACCENT, tags=t)
            b.text(x + 29, 1070, key, "sub", ui.ACCENT, "center", t)
            b.text(x + 76, 1070, label, "text", tags=t)
            b.click("key_" + key, action)
            x += 76 + b.wide(label, "text") + 56
        self.corner = b.text(1362, 1070, "Files · Version " + VERSION, "sub", ui.ACCENT, "e", (*body, "files"))
        b.click("files", lambda: os.startfile(DATA))

    def pulse(self):
        """Also runs while a dialog is open or tick() is waiting for something."""
        self.beat = time.monotonic()
        try:
            self.ui.guard()
        except (OSError, tk.TclError) as e:
            bg.log("WARN guard_failed type=%s" % type(e).__name__)
        self.pulsing = self.root.after(200, self.pulse)

    def watch(self):
        """If the window does not respond for 8 s, freeze.txt gets what it is stuck on (only places in the code, no
        inputs)."""
        told = False
        while not self.closed:
            time.sleep(1)
            stuck = time.monotonic() - self.beat > 8
            if stuck and not told:
                try:
                    with open(DATA / "freeze.txt", "w", encoding="utf-8") as f:
                        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Version " + VERSION + "\n")
                        f.flush()
                        faulthandler.dump_traceback(f, all_threads=True)
                except OSError:
                    pass
                bg.log("WARN window_stuck")
            told = stuck

    def background_off(self):
        """End the second session. If another program is stuck afterwards (graphics overlays), say so: otherwise it slows
        down the PC until it is ended."""
        before = bg.load_now() if self.background_live() else None
        bg.close_all()
        if before is None:
            return
        names = bg.after_close(before)
        if names and not self.cfg["bg_on"] and not self.bot.running:
            self.say("%s has been frozen since the second session ended and slows down the PC. Please end it in "
                     "Task Manager or restart the PC." % " and ".join("“%s”" % n for n in names))

    def background_live(self):
        """Is the second session open?"""
        return bool(bg.worker_status() or bg.host_status())

    def background_note(self, text):
        self.outer.text = text
        self.say(text)

    def wait_for(self, work, *args):
        """Slow work in its own thread, the window keeps responding."""
        box = {}

        def run():
            try:
                box["got"] = work(*args)
            except Exception as e:
                bg.log("WARN setup_step_failed type=%s" % type(e).__name__)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        while t.is_alive():
            self.root.update()
            time.sleep(0.02)
        return box.get("got")

    def background_setup(self, rdp=False):
        """Set up everything background mode needs. True = ready to go."""
        if self.setting or self.outer.busy():
            return False
        self.setting = True
        try:
            return self._setup(rdp)
        finally:
            self.setting = False

    def _setup(self, rdp):
        title = "Set up everything"

        def tell(code):
            m = bg.message(code)
            self.background_note(m["what"])
            self.ui.showwarning(title, m["what"] + "\n\nWhat to do next:\n"
                                   + "\n".join("• " + s for s in m["steps"]))

        sure = "Are you sure you want to do this?\n\n"
        back = "You can undo it later with “Reset”."
        if rdp:
            if not self.ui.askyesno(title, sure + "The connection to the second session does not work on this PC, "
                                                  "and Remote Desktop is off. The macro will turn Remote Desktop "
                                                  "on.\n\nWindows will then accept Remote Desktop connections. "
                                                  "Only someone who knows your password can sign in. The firewall "
                                                  "is not changed.\n\n" + back):
                self.background_note("Nothing changed.")
                return False
            self.background_note("Please answer the Windows prompt with Yes …")
            self.wait_for(bg.elevate, "rdp")
            if bg.facts()["rdp_off"]:
                tell("BG-UAC")
                return False
            self.background_note("Remote Desktop is on.")
            return True

        if os.path.normcase(str(HERE)).startswith(os.path.normcase(tempfile.gettempdir())):
            self.ui.showwarning(title, "The macro is running straight from the ZIP file. Extract it to its own "
                                       "folder first and open it there.")
            return False
        self.background_note("Checking your PC …")
        f = self.wait_for(bg.facts) or {}
        bg.log("setup " + bg.facts_line(f))
        codes = bg.issues({}, f)
        for code in ("BG-EDITION", "BG-PATCHED"):          # no program can change this
            if code in codes:
                tell(code)
                return False
        user, saved = os.environ.get("USERNAME", ""), bg.unprotect(self.cfg.get("bg_pw") or "")
        need_pw = not saved or self.wait_for(bg.password_ok, user, saved) is False
        blank = need_pw and bool(self.wait_for(bg.no_password, user))

        # list exactly what happens on this PC
        admin = [c for c in ("BG-CHILD", "BG-SERVICE", "BG-HELLO") if c in codes]
        steps = []
        if "BG-CHILD" in admin:
            steps.append("Windows may open a second session")
        if "BG-SERVICE" in admin:
            steps.append("the Windows service for it is started")
        if "BG-HELLO" in admin:
            steps.append("signing in with a password is allowed (PIN and face still work)")
        if blank:
            steps.append("your Windows account gets a password that you choose next. Windows will ask for it when "
                         "you sign in")
        if need_pw:
            steps.append("your Windows password is stored encrypted on this PC")
        steps.append("the switch “Fish in the background” turns on")
        if not self.ui.askyesno(title, sure + "The macro sets up your PC for background mode:\n"
                                + "\n".join("• " + x for x in steps)
                                + ("\n\nWindows will ask for admin rights." if admin else "")
                                + "\n\n" + back):
            self.background_note("Nothing changed.")
            return False
        if admin:
            self.background_note("Please answer the Windows prompt with Yes …")
            done = self.wait_for(bg.elevate, "enable")
            f = self.wait_for(bg.facts) or {}
            bg.log("setup " + bg.facts_line(f))
            codes = bg.issues({}, f)
            if any(c in codes for c in admin):
                tell("BG-UAC" if not done else "BG-RESTART")
                return False
        if "BG-NOROBLOX" in codes or "BG-STORE" in codes:
            tell("BG-STORE" if "BG-STORE" in codes else "BG-NOROBLOX")
            os.startfile("https://www.roblox.com/download")
            return False
        if need_pw:
            self.background_note("Windows password …")
            # without a saved password Windows asks later in the window itself, the PIN works there too
            if not (self.new_password() if blank else self.background_password() or True):
                self.background_note("Not finished yet: your Windows account needs a password. Press “Set up "
                                     "everything” again.")
                return False
        self.bg_on.set(True)
        self.background_switch()
        if "BG-RESTART" in codes:
            tell("BG-RESTART")
            return False
        self.background_note("Setup finished. Close Roblox here, then press F1.")
        self.ui.showinfo(title, "Done! How to fish in the background:\n\n1. Close Roblox on your normal desktop.\n"
                                "2. Press F1. Roblox opens in its own window and joins Fisch.\n    The first time "
                                "you may have to sign in to Roblox there.\n3. Walk to your fishing spot there and "
                                "press F1 again.")
        return True

    def background_reset(self):
        """Everything back to how it was before "Set up everything"."""
        if self.setting:
            return
        title = "Reset"
        if bg.other_benz():
            self.ui.showwarning(title, "Another macro is using the second session. Turn background mode off there "
                                       "first.")
            return
        made = self.cfg.get("bg_pw_made") == bg.me()       # password created by "Set up everything"
        if not self.ui.askyesno(title, "Are you sure?\n\n• Background mode ends and Roblox is closed there\n• the "
                                       "changed Windows settings go back to how they were\n• your saved Windows "
                                       "password is deleted here"
                                   + ("\n• the password created during setup is removed from Windows, you sign in "
                                      "without one again" if made else "")):
            return
        self.setting = True
        try:
            self.outer.stop()
            self.background_note("Resetting …")
            while self.outer.busy():                  # let a running start abort first
                self.root.update()
                time.sleep(0.02)
            self.wait_for(bg.close_all)
            self.bg_on.set(False)
            kept = made and self.wait_for(bg.change_password, bg.unprotect(self.cfg.get("bg_pw") or ""), "") != 0
            self.cfg.update(bg_on=False, bg_pw="", bg_pw_made="")
            save_config({"bg_on": False, "bg_pw": "", "bg_pw_made": ""})
            if kept:
                self.ui.showwarning(title, "Your Windows password could not be removed, for example because you "
                                           "changed it. You can change it yourself: Windows Settings → Accounts → "
                                           "Sign-in options.")
            if bg.changed():
                self.background_note("Please answer the Windows prompt with Yes …")
                self.wait_for(bg.elevate, "disable")
            if bg.changed():
                self.background_note("The Windows setting has not been reset yet.")
                self.ui.showwarning(title, "The Windows prompt was not confirmed. Press “Reset” again and then Yes.")
                return
            bg.log("reset done")
            self.background_note("Everything reset.")
            self.ui.showinfo(title, "Everything else is back to how it was." if kept else "Everything is back to how it was.")
        finally:
            self.setting = False

    def background_switch(self):
        on = self.bg_on.get()
        if on and self.bot.running:
            self.toggle_here()
        if not on and (self.background_live() or self.outer.busy()):
            if not self.ui.askyesno("Background", "The second session ends and Roblox is closed there. Continue?"):
                self.bg_on.set(True)
                return
        self.cfg["bg_on"] = on
        save_config({"bg_on": on})
        if on:
            self.say("Background on. Close Roblox here, then press F1.")
            return
        self.outer.cancel.set()
        threading.Thread(target=self.background_off, daemon=True).start()
        self.say("Background off.")

    def discord_setup(self):
        """Set up messages to a Discord channel."""
        if self.ui.modal:
            return
        title, note = "Discord messages", ""
        while True:
            link = bg.unprotect(self.cfg["dc_hook"])
            on = bool(self.cfg["dc_on"] and link)
            limit = dict(discord.LIMITS).get(self.cfg["dc_min"], "1/%s" % self.cfg["dc_min"])
            limit = "from " + limit if "/" in limit else limit.lower()
            text = ("The macro posts to your Discord channel: rare and new catches, lost fish, when it gets stuck "
                    "or stops, and a summary every hour.\n\n")
            if link:
                text += "Messages: %s\nSingle catches: %s" % ("on" if on else "off", limit)
                buttons = (("Test", "test"), ("Catches", "limit"), ("New link", "link"),
                           ("Turn off" if on else "Turn on", "switch"), ("Close", None))
            else:
                text += ("How to do it in Discord:\n1. Edit the channel (gear next to it)\n2. Integrations → "
                         "Webhooks → New Webhook\n3. “Copy Webhook URL”\n4. Press “Paste link” here")
                buttons = (("Paste link", "link"), ("Close", None))
            pick = self.ui.dialog(title, text + ("\n\n" + note if note else ""), buttons, None)
            note = ""
            if pick is None:
                return
            if pick == "link":
                new = self.ui.askstring(title, "Paste the webhook link here (Ctrl+V).\n\nDo not share it: anyone "
                                               "who has it can post in your channel. Windows encrypts it and it "
                                               "stays on this PC. Leave empty = delete.")
                if new is None:
                    continue
                new = new.strip()
                if new and not discord.valid(new):
                    note = "This is not a Discord webhook link. Please copy the whole link again."
                    continue
                self.keep_discord(dc_hook=bg.protect(new), dc_on=bool(new))
                note = "Saved. Press “Test” to see if it works." if new else "Link deleted."
            elif pick == "switch":
                self.keep_discord(dc_on=not on)
            elif pick == "limit":
                got = self.ui.dialog("Single catches", "From which rarity should a catch get its own message? All "
                                                       "others are counted in the summary.", tuple((t, n) for n, t in discord.LIMITS), None)
                if got is not None:
                    self.keep_discord(dc_min=got)
            elif pick == "test":
                why = self.wait_for(discord.post, link, "✅ It works!", "Your Benz Fisch Macro will post here from "
                                                                        "now on.",
                                    discord.GREEN)
                note = ("Test message sent, check your channel." if why == "" else
                        "The link is no longer valid. Create a new one in Discord." if why == "gone" else
                        "Did not work: %s." % (why or "Error"))

    def keep_discord(self, **new):
        self.cfg.update(new)
        save_config(new)

    def choose_rod(self, name):
        self.cfg["rod"] = name
        save_config({"rod": name})

    def background_size(self, size):
        self.cfg["bg_size"] = size
        save_config({"bg_size": size})
        if self.background_live():
            self.outer.text = "The new resolution applies once you turn background mode off and on again."

    def background_show(self):
        if bg.host_status():
            # own thread: if the other window is stuck, this one is not
            threading.Thread(target=self.quietly, args=(bg.open_viewer, dict(self.cfg)), daemon=True).start()
        else:
            self.outer.text = "No window is open yet. Turn on “Fish in the background” first, then press F1."
            self.say(self.outer.text)

    @staticmethod
    def quietly(work, *args):
        try:
            work(*args)
        except Exception as e:
            bg.log("WARN %s_failed type=%s" % (work.__name__, type(e).__name__))

    def keep_password(self, text):
        self.cfg["bg_pw"] = bg.protect(text)
        save_config({"bg_pw": self.cfg["bg_pw"]})

    def background_password(self):
        """Ask for the password until Windows accepts it. True = saved."""
        hint = ""
        while True:
            text = self.ui.askstring(
                "Windows password", hint + "Type your Windows password, not the PIN. For a Microsoft account it is "
                                           "the password of your e-mail address.\n\nWindows encrypts it and it "
                                           "stays on this PC. Leave empty = delete.")
            if text is None:
                return False
            if text and self.wait_for(bg.password_ok, os.environ.get("USERNAME", ""), text) is False:
                hint = ("Windows does not accept this password. Did you type the PIN? Forgot it? You can reset it "
                        "on account.microsoft.com.\n\n")
                continue
            self.keep_password(text)
            return bool(text)

    def new_password(self):
        """The account has no password: create one. "Reset" removes it again."""
        title, hint = "New Windows password", ""
        while True:
            text = self.ui.askstring(title, hint + "Your Windows account has no password yet. Choose one and write "
                                                   "it down: Windows will ask for it when you sign in.")
            if text is None:
                return False
            if not text:
                hint = "The password must not be empty.\n\n"
                continue
            again = self.ui.askstring(title, "Type the new password again to be safe.")
            if again is None:
                return False
            if again != text:
                hint = "The two entries were different.\n\n"
                continue
            if self.wait_for(bg.change_password, "", text) != 0:
                hint = "Windows does not accept this password, maybe it is too short.\n\n"
                continue
            self.cfg["bg_pw_made"] = bg.me()
            save_config({"bg_pw_made": bg.me()})
            self.keep_password(text)
            return True

    def background_tick(self):
        """Once per second: show the state of the second session."""
        if self.outer.fix and not self.outer.busy() and not self.setting:
            fix, self.outer.fix = self.outer.fix, None
            if self.background_setup(rdp=fix == "rdp") and fix == "rdp":   # otherwise the end says "press F1"
                self.outer.start()
        if time.time() - self.bg_seen > 1:
            self.bg_seen = time.time()
            self.bg_state = bg.summary(self.cfg)
            self.text = self.outer.text or self.bg_state["line"]
            if not self.outer.text and self.bg_state["state"] == "ready" and self.bg_state["phase"]:
                self.text += "\nLast time: " + self.bg_state["phase"]

    def say(self, text):           # also called from the bot thread
        self.text = text

    def speed_switch(self):
        """Before switching on, say what speed mode needs."""
        if self.vars["speed"].get() and not self.ui.askyesno(
                "Speed mode", "Shaking and casting are then as fast as possible.\n\nThis only works with a good "
                               "PC: Fisch should run smoothly at 60 FPS or more. The processor has more to do. "
                               "Casts are always short, so there are no perfect casts.\n\nIf something does not "
                               "work, just turn it off again. Turn it on?"):
            self.vars["speed"].set(False)
        self.save()

    def scan_switch(self):
        self.save()
        if not self.cfg["scan"]:
            return
        if not self.overlay().works:
            self.vars["scan"].set(False)
            self.save()
            self.ui.showwarning("Scan view", "Your Windows is too old for this. It needs Windows 10 version 2004 "
                                               "or newer, or Windows 11.")
        elif self.cfg["bg_on"]:
            self.note("The scan view only works in the normal window, not in background mode.")
        else:
            self.say("Scan view on. You will see it once the macro is running.")

    def overlay(self):
        if self.scan is None:
            self.scan = scan.Overlay(self.root, max(1.0, self.root.winfo_fpixels("1i") / 96))
            self.root.focus_force()
        return self.scan

    def scan_tick(self):
        """About 20 times per second. Only visible while the macro runs and Roblox is in front."""
        bot = self.bot
        bot.marks.on = on = bool(self.cfg["scan"] and bot.running and not self.cfg["bg_on"])
        if on and self.scan and bot.size and time.perf_counter() - bot.seen_at < 0.4:
            self.scan.show(bot.win, bot.marks, bot.mark_names(), bot.last_said)
        elif self.scan:
            self.scan.hide()

    def save(self):
        for k, v in self.vars.items():
            self.cfg[k] = v.get()
        save_config({k: self.cfg[k] for k in self.vars})

    def toggle(self):
        if self.setting:
            return
        if not self.cfg["bg_on"]:
            self.toggle_here()
        elif self.outer.busy() or self.bg_state.get("running") or self.bg_state.get("state") == "starting":
            self.outer.stop()
        else:
            self.outer.start()
        self.bg_seen = 0.0

    def toggle_here(self):
        self.bot.need_rod = self.bot.need_setup = True
        self.bot.by_hand = "F1"
        self.bot.running = not self.bot.running
        if self.bot.running:
            hwnd = user32.FindWindowW(None, "Roblox")
            if hwnd:
                user32.SetForegroundWindow(hwnd)
            self.say("Started")
        else:
            self.say("Stopped")

    def report(self, show=False):
        """Everything for helping into a ZIP file. show: open it in Explorer afterwards (only on a click, not in the
        middle of the game)."""
        if self.reporting:
            return
        self.reporting = True
        self.note("Creating report …")

        def work():
            try:
                if self.cfg["bg_on"]:
                    if bg.worker_status():
                        bg.send("shot")
                        time.sleep(2.5)          # the second session takes the picture
                elif self.bot.window():
                    save_shot(self.bot, self.text)
                self.bot.trace.flush()
                path = trace.report(self.cfg)
                self.note("Report ready: %s. Find it under Files → reports." % path.name)
                if show:
                    subprocess.Popen('explorer /select,"%s"' % path)
            except Exception as e:
                bg.log("WARN report_failed type=%s" % type(e).__name__)
                self.note("The report could not be created (%s)." % type(e).__name__)
            finally:
                self.reporting = False
        threading.Thread(target=work, daemon=True).start()

    def note(self, text):
        """Message that stays visible even when background mode is on."""
        if self.cfg["bg_on"]:
            self.outer.text = text
            self.bg_seen = 0.0
        self.say(text)

    def tick(self):
        """Every 25 ms. An error here must not switch off the keys for good."""
        self.next = None
        try:
            self._tick()
        except Exception as e:
            if not self.closed:
                bg.log("WARN tick_failed type=%s msg=\"%s\"" % (type(e).__name__, e))
        if not self.closed:
            self.next = self.root.after(25, self.tick)

    def _tick(self):
        for vk, action in ((VK_F1, self.toggle), (VK_F7, self.report), (VK_F8, self.close)):
            down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
            pressed = down and not self.keys[vk]
            self.keys[vk] = down
            # while a question is open, F1 may only stop a running macro
            if pressed and (not self.ui.modal or (vk == VK_F1 and self.bot.running)):
                if action() is not False and vk == VK_F8:
                    return
        self.scan_turn ^= 1
        if self.scan_turn:
            self.scan_tick()
        run = self.bot.running
        if run != self.was_running:
            # move the window out of the way so that it covers nothing
            self.ui.minimize() if run else self.ui.restore()
            self.was_running = run
        if self.cfg["bg_on"]:
            self.background_tick()
            run = self.outer.busy() or bool(self.bg_state.get("running")) or self.bg_state.get("state") == "starting"
        busy = run and self.cfg["bg_on"] and not self.bg_state.get("running")
        self.ui.status(self.text, "Macro is starting …" if busy else "Macro running" if run else "Macro stopped",
                       ui.BUSY if busy else ui.ACTIVE if run else ui.DIM, "stop" if run else "play")

    def close(self):
        if self.setting:
            self.say("One moment, something is still being set up. You can close the macro after that.")
            self.ui.status(self.text, "Please wait …", ui.BUSY, "play")
            return False                 # finish the setup or reset first
        if self.cfg["bg_on"] and self.background_live():
            end = self.ui.askyesnocancel(
                "Background", "The second session with Roblox is still running.\n\nYes: end it and close Roblox "
                               "there\nNo: keep Roblox open, only the macro stops")
            if end is None:
                return False
            if end:
                self.setting = True      # do not close or start again until then
                self.say("Closing the second session …")
                self.ui.status(self.text, "Please wait …", ui.BUSY, "play")
                self.wait_for(bg.close_all)
                self.setting = False
            else:
                self.outer.stop()
        self.closed = True
        self.bot.running = False
        self.bot.quit = True
        self.thread.join(3.0)
        for t in (self.next, self.pulsing):
            if t:
                self.root.after_cancel(t)
        self.root.destroy()


def selftest(image, out):
    """Checks in the finished EXE whether everything bundled works."""
    img = cv2.imdecode(np.fromfile(image, np.uint8), cv2.IMREAD_COLOR)
    res = {"shake": ShakeFinder().state(img),
           "icon": (RES / "Fish_Macro.ico").exists(), "folder": str(HERE)}
    w = ui.Window("Self-test", RES / "Fish_Macro.ico")
    res["scan"] = scan.Overlay(w.root).works
    res["version"] = VERSION
    res["gui"] = bool(w.board.pic(ui.icon, "gear", 20, ui.ACCENT).width())
    w.root.destroy()
    res["fish"] = len(discord.names()[0])
    Path(out).write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    for name in ("stdout", "stderr"):          # missing in an EXE without a console
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    args = sys.argv[1:]
    if args[:1] != ["--selftest"] and DATA.is_dir():
        os.chdir(DATA)                           # otherwise Roblox, as a child process, keeps the program folder in use
    if args[:1] == ["--bg-admin"]:
        sys.exit(bg.admin(args[1] if len(args) > 1 else ""))
    if args[:1] == ["--bg-host"]:
        size = "x".join(args[1:3])
        sys.exit(bg.host_main(*map(int, args[1:3])) if size in bg.SIZES else 2)
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    if args[:1] == ["--bg-worker"]:
        where = bg.find_session()
        if where is None:                        # normal sign-in, not the second session
            sys.exit(0)
        bg.WORKER = True
        bg.log("worker_up session=%s" % bg.session_of(os.getpid()))
        bg.Worker(Hidden(), where).loop()
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2], sys.argv[3])
    else:
        paths.prepare()
        os.chdir(DATA)
        App().root.mainloop()
