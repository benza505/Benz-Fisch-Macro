"""Looks whether a newer version is on GitHub. It only shows a hint: nothing is downloaded or installed, and nothing about you or
your PC is sent. It asks the public GitHub page once at the start and then every six hours."""
import json
import re
import threading
import time
import urllib.request

from version import VERSION

PAGE = "https://github.com/benza505/Benz-Fisch-Macro/releases/latest"
ASK = "https://api.github.com/repos/benza505/Benz-Fisch-Macro/releases/latest"
EVERY_S = 6 * 3600


def number(tag):
    """"v0.0.27" -> (0, 0, 27), None if it is not a version."""
    m = re.fullmatch(r"v?(\d{1,4})\.(\d{1,4})\.(\d{1,4})", str(tag).strip())
    return tuple(map(int, m.groups())) if m else None


def newest():
    """Number of the newest release, None if it cannot be found out right now."""
    ask = urllib.request.Request(ASK, headers={"User-Agent": "Benz-Fisch-Macro", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(ask, timeout=10) as r:
            return number(json.loads(r.read(1 << 20))["tag_name"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Watch:
    """Runs in its own thread. found is the newer version as text, None if there is none."""

    def __init__(self):
        self.found = None
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.found:
            got = newest()
            if got and got > number(VERSION):
                self.found = "%d.%d.%d" % got
                return
            time.sleep(EVERY_S)
