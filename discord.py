"""Messages to a Discord channel: rare catches, lost fish, problems, stops and a summary every hour.

It reads the line the game shows after a catch and, when nothing happens for longer, the Roblox message in the middle.
Everything runs in its own threads and does not slow down the fishing. The webhook link is secret: it is stored
encrypted in the config and never goes into the log or into messages."""
import json
import queue
import re
import threading
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher, get_close_matches
from functools import lru_cache

import cv2
import httpx
import mss
import numpy as np

import ocr
from paths import RES

HOOK = re.compile(r"https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api/(?:v\d+/)?webhooks/\d{5,25}/[\w-]{20,120}")
LIMITS = ((0, "All"), (100, "1/100"), (1000, "1/1,000"), (10000, "1/10,000"), (-1, "None"))
GREEN, RED, YELLOW, BLUE = 0x34D399, 0xE5484D, 0xFBBF24, 0x00C8E8
CAUGHT = re.compile(r"caught\W*an?\s+(.+?)\s*at\s*([\dIlO][\dIlO.,]*)\s*k?g", re.I)     # 0 and 1 are often read as O and I
CHANCE = re.compile(r"(?<![\d.,])[1Il]/(\d{1,3}(?:[.,]\d{3})+|\d+)(?!\d)", re.I)
CUT_OFF = re.compile(r"(?:error|fehler)\s*-?code\W*(\d{3})", re.I)       # this is what the Roblox message says
CODES = {"267": "The game kicked you from the server.", "273": "Your account signed in somewhere else.",
         "277": "The internet connection was lost.", "278": "You were inactive for 20 minutes.",
         "288": "The server was shut down."}
QUIET = 300                              # seconds without reeling, then something is wrong
STREAK = re.compile(r"str\w*\s+\w{1,2}\s+([\d.,]+)\s+\w{2,4}\s+end", re.I)


def band_of(w, h, tall=False):
    """Where the catch message is: (x0, y0, x1, y1, line spacing). Measured for real at 1280x720, 1920x1080 and
    2560x1377: the text grows with the width, but the lowest line is not at the same proportion from the edge. tall =
    larger area in case it does not fit at another window size."""
    step = max(16.0, w * 0.0148)
    low = 0.889 * h - 87
    up, down = (6.5, 3.0) if tall else (3.4, 1.2)
    return round(w * 0.2), round(max(0, low - up * step)), round(w * 0.8), round(min(h, low + down * step)), step


def letters(text):
    return re.sub("[^a-z]", "", plain(text).lower())


@lru_cache(None)
def names():
    """All known fish and mutations as {letters only: correct name}."""
    fish, extra = {}, {}
    try:
        for line in (RES / "fish.txt").read_text("utf-8").splitlines():
            if line and line[0] != "#":
                (extra if line[0] == "+" else fish)[letters(line)] = line.lstrip("+")
    except OSError:
        pass                                 # works without the list too, just with more reading errors
    return fish, extra


@lru_cache(2000)
def correct(text):
    """Split a name that was read into (mutations, fish, match). Match: 2 = exactly in the list, 1 = small reading error,
    0 = unknown."""
    fish, extra = names()
    words = text.split()
    ends = [(i, letters("".join(words[i:]))) for i in range(len(words))]
    at = next((i for i, end in ends if end in fish), None)
    sure = 2
    if at is not None:
        found = fish[ends[at][1]]
    else:
        sure, best = 1, (0.0, None, None)
        for i, end in ends:
            if len(end) > 4:
                for near in get_close_matches(end, fish, 1, 0.84):
                    best = max(best, (SequenceMatcher(None, end, near).ratio(), i, near), key=lambda b: b[0])
        if not best[2]:
            return "", text, 0
        at, found = best[1], fish[best[2]]
    front, i = [], 0
    while i < at:
        for n in (3, 2, 1):                      # some mutations consist of several words
            near = i + n <= at and get_close_matches(letters("".join(words[i:i + n])), extra, 1, 0.8)
            if near and n > 1 and len(re.split("[ -]", extra[near[0]])) != n:
                near = []
            if near or n == 1:
                front.append(extra[near[0]] if near else words[i])
                i += n
                break
    return " ".join(front), found, sure


def valid(link):
    return bool(HOOK.fullmatch(link or ""))


def number(n):
    return "{:,}".format(n)


def plain(text):
    """The English names have no accents, text recognition sometimes adds some."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def alike(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


class Catch:
    """Collects several looks at the catch message and picks the most likely result."""

    def __init__(self, reader, before=None, known=()):
        self.reader, self.before, self.known = reader, before, known
        self.fish, self.twice, self.streaks = [], Counter(), Counter()
        self.record = self.looks = self.new = 0
        self.picture = self.last = None

    def look(self, band, t, step=None):
        """band = area band_of of the window, t = seconds since reeling, step = line spacing in it."""
        self.looks += 1
        self.last = band
        k = 57 / (step or band.shape[0] / 4.6)           # always read the text at the same size
        img = cv2.resize(band, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        top = img.max(2)
        # only the bright text, dark on white; then everything, otherwise dark prefixes like "Darkened" are missing
        views = [255 - np.clip((top.astype(np.int16) - 110) * 2.2, 0, 255).astype(np.uint8), top, img]
        for i, view in enumerate(views):
            if i == 2 and self.fish and self.fish[-1]["t"] == t:
                break
            self.read([plain(s) for s in self.reader.lines(view)], t, band)

    def read(self, lines, t, band=None):
        main = None
        for line in lines:
            m = STREAK.search(line)
            if m:
                self.streaks[re.sub(r"\D", "", m[1])] += 1
            self.record += "highest" in line.lower()
            self.new += bool(re.search(r"new\s*catch", line, re.I))
            m = CAUGHT.search(line)
            if not m or not re.search(r"\byou?\b|\byo", line[:m.start()], re.I):
                continue                         # "Somebody has caught ..." is not our fish
            name = re.sub(r"[^A-Za-z' -]", "", m[1])
            name = " ".join(w.strip("'-") for w in name.split()).strip()
            kg = re.sub("[Oo]", "0", re.sub("[IiLl]", "1", m[2])).replace(",", ".").strip(".")
            if len(name) < 3:
                continue
            if "uplicate" in line[:m.start()]:
                self.twice[name] += 1
                continue
            c = CHANCE.search(line[m.end():])
            main = dict(t=t, name=name, kg=kg, chance=int(re.sub(r"\D", "", c[1])) if c else None)     # the lowest one is the new one
        if main:
            self.fish.append(main)
            if band is not None:
                self.picture = band.copy()

    def groups(self):
        out = []
        for f in self.fish:
            for g in out:
                if g[0]["kg"] == f["kg"] and (alike(g[0]["name"], f["name"]) > 0.55 or
                                              g[0]["name"].split()[-1] == f["name"].split()[-1]):
                    g.append(f)
                    break
            else:
                out.append([f])
        return out

    def best(self):
        """The catch as a dict or None."""
        groups = [g for g in self.groups() if not self.old(g)]
        if not groups:
            return None
        most = max(map(len, groups))
        g = max((g for g in groups if len(g) >= min(2, most)), key=lambda g: (g[-1]["t"], len(g)))
        found = [(correct(f["name"]), f) for f in g]
        sure = max(c[2] for c, _ in found)
        fish = None
        if sure:                                 # is in the fish list: exact matches count more than similar ones
            count = Counter()
            for c, _ in found:
                count[c[1]] += (0, 1, 3)[c[2]]
            count.pop("", None)
            fish = count.most_common(1)[0][0]
            read = Counter((c[0] + " " + fish).strip() for c, _ in found if c[1] == fish and c[2])
        else:
            read = Counter(f["name"] for f in g)
        name, votes = read.most_common(1)[0]
        if fish:                                 # the dark or colourful mutation in front is often missing in single looks
            name = max((n for n, k in read.items() if k >= min(2, votes)), key=lambda n: (len(n.split()), read[n]))
            votes = sum(read.values())
        for longer, n in () if fish else read.most_common():    # "Darkened Snowglobe Sculpin": the dark prefix is often missing
            head, _, tail = longer.partition(" ")
            if re.fullmatch("[A-Z][a-z]{3,}", head) and alike(tail, name) > 0.85 \
                    and alike(head, name.split()[0]) < 0.6:
                name, votes = head + " " + name, max(n, votes)
                break
        if votes < 2 and not fish:
            near = max(self.known, key=lambda k: alike(k, name), default=None)
            if near and alike(near, name) > 0.84:
                name, votes = near, 2
        chance = Counter(f["chance"] for f in g if f["chance"])
        chance, seen = chance.most_common(1)[0] if chance else (None, 0)
        return dict(name=name, kg=g[0]["kg"], chance=chance if seen >= 2 else None, sure=votes >= (2 if fish else 4) or sure == 2, votes=votes,
                    fish=fish, extra=name[:-len(fish)].strip() if fish else "", new=self.new >= 2,
                    twice=self.double(name), record=self.record >= 2)

    def double(self, name):
        """Name of the duplicated fish. It ends like the other one, that helps against reading errors."""
        if not self.twice:
            return None
        read = Counter()
        for n, k in self.twice.items():
            front, fish, hit = correct(n)
            if hit:
                read[(front + " " + fish).strip()] += k * hit
        if read:
            return read.most_common(1)[0][0]
        found, words = self.twice.most_common(1)[0][0], name.split()
        for i in range(len(words)):
            tail = " ".join(words[i:])
            head, end = found[:-len(tail)].strip(), found[-len(tail):]
            if head and alike(end, tail) > 0.8:
                return head + " " + tail
        return found

    def old(self, g):
        """The message of the previous fish is still fading out."""
        b = self.before
        return bool(b) and g[-1]["t"] < 1.2 and g[0]["kg"] == b["kg"] and alike(g[0]["name"], b["name"]) > 0.55

    def streak(self):
        return int(self.streaks.most_common(1)[0][0] or 0) if self.streaks else None

    def done(self, t):
        b = self.best() if t > 1.4 else None
        return bool(b) and b["votes"] >= 4 and bool(b["chance"])


def post(link, title, text, color, picture=None):
    """Sends a message. "" = delivered, "gone" = link no longer valid, otherwise the reason."""
    if not valid(link):
        return "gone"
    embed = {"title": title, "description": text[:3500], "color": color}
    files = None
    if picture is not None:
        ok, buf = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            embed["image"] = {"url": "attachment://picture.jpg"}
            files = {"files[0]": ("picture.jpg", buf.tobytes(), "image/jpeg")}
    body = {"username": "Benz Fisch Macro", "embeds": [embed], "allowed_mentions": {"parse": []}}
    why = "no connection"
    for wait in (2, 6, 0):
        try:
            r = httpx.post(link, data={"payload_json": json.dumps(body)}, files=files, timeout=15) if files else \
                httpx.post(link, json=body, timeout=15)
            if r.status_code < 300:
                return ""
            if r.status_code in (401, 403, 404):
                return "gone"
            why = "Discord answered %d" % r.status_code
            if r.status_code == 429:             # too many messages: wait as long as Discord says
                try:
                    wait = min(60.0, float(r.json().get("retry_after", 5)) + 0.5) if wait else 0
                except (ValueError, AttributeError, TypeError):
                    pass
            elif r.status_code < 500:
                return why
        except httpx.HTTPError as e:
            why = "no connection (%s)" % type(e).__name__        # never the text itself: it may contain the link
        if wait:
            time.sleep(wait)
    return why


class News:
    """Belongs to a bot. settings() returns (link, limit) or None when nothing should be posted."""

    def __init__(self, bot, settings, send=post):
        self.bot, self.settings, self.post = bot, settings, send
        self.jobs, self.out = queue.Queue(20), queue.Queue(60)
        self.dead = None                     # this link is no longer valid
        self.known = Counter()               # names read with certainty
        self.before = None
        self.clear()
        self.hour = self.empty()
        self.started = False
        self.trouble = self.trouble_at = None    # reported problem, until a fish bites again
        self.fish_at = self.asked_at = self.begun = self.quiet_from = time.perf_counter()

    @staticmethod
    def empty():
        return dict(since=time.time(), caught=0, lost=0, names=Counter(), top=None)

    def clear(self):
        self.all = self.empty()

    def on(self):
        try:
            s = self.settings()
        except Exception:
            return None
        return s if s and s[0] != self.dead else None

    # ---------------------------------------------- calls from the fishing (must return at once)
    def put(self, *job):
        if not self.started:
            self.started = True
            threading.Thread(target=self.work, daemon=True).start()
            threading.Thread(target=self.sender, daemon=True).start()
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            pass

    def begin(self):
        self.fish_at = self.begun = time.perf_counter()
        self.put("begin")

    def reel(self, good, seconds, strips, fill=None):
        self.fish_at = time.perf_counter()
        self.put("reel", good, seconds, strips, time.perf_counter(), fill)

    def end(self, why, by_hand):
        self.put("end", why, by_hand)

    # ---------------------------------------------- own thread
    def work(self):
        reader = self.sct = None             # only create it when something is really posted
        while True:
            try:
                job = self.jobs.get(timeout=20)
            except queue.Empty:
                job = ("tick",)
            try:
                if job[0] == "begin":
                    self.clear()
                    self.hour, self.before, self.trouble = self.empty(), None, None
                elif self.on():
                    if job[0] == "reel":
                        reader, self.sct = reader or ocr.Reader(), self.sct or mss.MSS()
                        self.fish(reader, *job[1:])
                    elif job[0] == "end":
                        self.stopped(*job[1:], reader)
                    if self.bot.running:
                        if not reader or not self.sct:
                            reader, self.sct = reader or ocr.Reader(), self.sct or mss.MSS()
                        self.watch(reader)
                    if self.bot.running and time.time() - self.hour["since"] >= 3600:
                        self.say("📊 Last hour", self.summary(self.hour), BLUE)
                        self.hour = self.empty()
            except Exception as e:               # Discord must never disturb the fishing
                self.bot.trace.log("DISCORD", error=type(e).__name__)

    def band(self, tall=False):
        """(picture, line spacing) or None. Only when Roblox is really in front, otherwise something else would be in the
        picture."""
        bot = self.bot
        if not bot.running or time.perf_counter() - bot.seen_at > 0.4:
            return None
        x, y, w, h = bot.win
        x0, y0, x1, y1, step = band_of(w, h, tall)
        s = self.sct.grab({"left": x + x0, "top": y + y0, "width": x1 - x0, "height": y1 - y0})
        return np.frombuffer(s.raw, np.uint8).reshape(s.height, s.width, 4)[..., :3].copy(), step

    def cut_off(self, reader):
        """Does Roblox show "Disconnected"? Then the reason, otherwise None."""
        bot = self.bot
        if not reader or not reader.ok or not self.sct or time.perf_counter() - bot.seen_at > 1.5:
            return None
        x, y, w, h = bot.win
        s = self.sct.grab({"left": x + w // 4, "top": y + h // 4, "width": w // 2, "height": h // 2})
        img = np.frombuffer(s.raw, np.uint8).reshape(s.height, s.width, 4)[..., :3]
        m = CUT_OFF.search(" ".join(reader.lines(img)))
        return m and "Roblox lost the connection to the server. %s (error code %s)" % (CODES.get(m[1], ""), m[1])

    def problem(self, reader):
        """(kind, text) when nothing works right now, otherwise None."""
        now = time.perf_counter()
        away, quiet = now - max(self.bot.seen_at, self.begun), now - self.fish_at
        if away > 20:
            state = self.bot.game()
            if state == "closed":
                return "closed", "Roblox is closed or has crashed."
            if state == "frozen":
                return "frozen", "Roblox is not responding."
            if away > QUIET and quiet > QUIET:
                return "covered", ("Roblox has not been in front for 5 minutes. The macro waits until you bring it "
                                    "back.")
        elif quiet > 60:
            why = self.cut_off(reader)
            if why:
                return "disconnected", why
            if quiet > (90 if self.bot.rests else QUIET) and self.bot.cfg["auto_cast"]:
                return "quiet", ("No fish has bitten for %s. The macro keeps trying. Maybe your character is no "
                                 "longer at the water.") % ("5 minutes" if quiet > QUIET else "over a minute")
        return None

    def watch(self, reader):
        """Reports every problem once, and again when fishing continues."""
        now = time.perf_counter()
        if self.trouble and self.fish_at > self.trouble_at:
            self.say("✅ Fishing again", "Pause: about %d minutes." % max(1, round((self.fish_at - self.quiet_from) / 60)), GREEN)
            self.trouble = None
        if now - self.asked_at < 15:
            return
        self.asked_at = now
        got = self.problem(reader)
        if got and got[0] != self.trouble:
            self.trouble_at, self.quiet_from = now, self.fish_at
            self.trouble = got[0]
            self.bot.trace.log("PROBLEM", kind=got[0])
            self.say("⚠️ Macro is stuck", got[1], YELLOW)

    def fish(self, reader, good, seconds, strips, begin, fill=None):
        c = Catch(reader, self.before, [n for n, k in self.known.items() if k >= 2])
        while reader.ok:
            t = time.perf_counter() - begin
            if t > 4.2 or c.done(t) or not self.jobs.empty() and t > 1.5:
                break
            got = self.band(tall=not c.fish and c.looks % 2 == 1)
            if got:
                c.look(got[0], t, got[1])
            time.sleep(0.3)
        self.judge(c, good, seconds, strips, fill)

    def judge(self, c, good, seconds, strips, fill=None):
        if fill:                                 # the progress at the end tells it better than the time in the bar
            good = good if 0.45 < fill < 0.75 else fill >= 0.75
        f, streak = c.best(), c.streak()
        self.bot.trace.log("CATCH", **({"name": f["name"].replace(" ", "_"), "kg": f["kg"], "chance": f["chance"], "votes": f["votes"]}
                                      if f else {"read": "no"}), looks=c.looks, streak_end=streak)
        if not f and good and c.last is not None:
            self.bot.trace.picture("catch_nothing", c.last, 4)
        if streak is not None:
            f = None                             # the game says so itself: lost
        elif not f and not good and seconds < 1.5:
            return                               # was probably no reeling at all
        if f or good and streak is None:
            for s in (self.all, self.hour):
                s["caught"] += 1
                if f:
                    s["names"][f["name"]] += 1
                    if f["chance"] and (not s["top"] or f["chance"] > s["top"]["chance"]):
                        s["top"] = f
            if not f:
                return
            self.before = f
            self.known[f["name"]] += f["votes"] >= 3
            limit = self.on()[1]
            if limit == 0 or limit > 0 and (f["new"] or (f["chance"] or 0) >= limit):
                self.say(("🆕 " if f["new"] else "🎣 ") + f["name"] + ("" if f["sure"] else " (name uncertain)"), self.about(f), GREEN,
                         None if f["sure"] else c.picture)
            return
        for s in (self.all, self.hour):
            s["lost"] += 1
        text = "After %.0f seconds of reeling." % seconds
        if streak:
            text = "**Your streak of %s has ended.**\n" % number(streak) + text
        pic = None
        if strips:
            wide = min(s.shape[1] for s in strips)
            pic = np.vstack([s[:, :wide] for s in strips])
        self.say("❌ Fish lost", text, RED, pic)

    @staticmethod
    def about(f):
        out = ["Fish: **%s**" % f["fish"], "Mutation: **%s**" % f["extra"]] if f["extra"] else []
        out.append("Weight: **%s kg**" % f["kg"])
        if f["chance"]:
            out.append("Rarity: **1/%s**" % number(f["chance"]))
        if f["new"]:
            out.append("📖 New in your bestiary!")
        if f["record"]:
            out.append("🏆 New record weight!")
        if f["twice"]:
            out.append("✨ Duplicate: %s" % f["twice"])
        return "\n".join(out)

    @staticmethod
    def summary(s):
        n = s["caught"] + s["lost"]
        out = ["Caught: **%d**" % s["caught"], "Lost: **%d**" % s["lost"]]
        if n:
            out.append("Success: **%d%%**" % (100 * s["caught"] // n))
        if s["top"]:
            out.append("Rarest catch: **%s** (1/%s)" % (s["top"]["name"], number(s["top"]["chance"])))
        if s["names"]:
            out.append("Most common: " + ", ".join("%d× %s" % (k, name) for name, k in s["names"].most_common(5)))
        return "\n".join(out)

    def stopped(self, why, by_hand, reader=None):
        s = self.all
        if by_hand and not s["caught"] + s["lost"]:
            return
        m = int((time.time() - s["since"]) / 60)
        if not by_hand:
            more = "Roblox is closed or has crashed." if self.bot.game() == "closed" else self.cut_off(reader)
            why += "\n" + more if more else ""
        text = ("" if by_hand else "**Reason:** %s\n\n" % why) + "Runtime: %d:%02d hours\n" % divmod(m, 60) + self.summary(s)
        self.say("⏹️ Macro stopped" if by_hand else "⚠️ Macro stopped", text, BLUE if by_hand else YELLOW)

    def say(self, title, text, color, picture=None):
        try:
            self.out.put_nowait((title, text, color, picture))
        except queue.Full:
            pass

    def sender(self):
        while True:
            job = self.out.get()
            s = self.on()
            if not s:
                continue
            why = self.post(s[0], *job)
            if why == "gone":
                self.dead = s[0]
            if why:
                self.bot.trace.log("DISCORD", error="link no longer valid" if why == "gone" else why)
            time.sleep(0.5)
