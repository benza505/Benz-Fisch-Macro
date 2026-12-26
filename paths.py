"""Where things live. Everything personal (settings, logs, diagnostic pictures, reports) is kept outside the program
folder, in %LOCALAPPDATA%\\Benz Fisch Macro English."""
import os
import shutil
import sys
from pathlib import Path

NAME = "Benz Fisch Macro"
FROZEN = getattr(sys, "frozen", False)
RES = Path(__file__).resolve().parent                                  # bundled files (inside the EXE: unpacked)
HERE = Path(sys.executable).resolve().parent if FROZEN else RES        # program folder
DATA = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / (NAME + " English")


def prepare():
    """On a normal start: create the data folder and take over an old config.json next to the EXE once."""
    DATA.mkdir(parents=True, exist_ok=True)
    old, new = HERE / "config.json", DATA / "config.json"
    if old.is_file() and not new.exists():
        tmp = new.with_suffix(".%d.tmp" % os.getpid())
        shutil.copyfile(old, tmp)
        os.replace(tmp, new)
