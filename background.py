"""Background mode: Roblox runs in a second Windows session (child session of the same account) in a window.

The main window starts a viewer (the Remote Desktop control of Windows, ConnectToChildSession). An invisible copy of
the macro runs in the second session; it simply reads the screen there and uses mouse and keyboard. It does not touch
Roblox itself. Both sides talk through small JSON files.

Taken from "Benz Makro Experimental" (background_mode.py), which is partly based on MMacro 1.4.2 `bgmode.py` by Manas
(GPL-3.0, see LICENSE and ORIGIN.md)."""
import base64
import ctypes
import hashlib
import json
import ntpath
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from ctypes import wintypes
from pathlib import Path

from paths import DATA

SIZES = ("1280x720", "1600x900", "1920x1080", "2560x1440")       # the one list: GUI dropdown, viewer and session size
DEFAULT_SIZE = "1920x1080"
STALE_S = 15.0
NO_WORKER_S = 60
CONNECT_WAIT_S = 180
SIGN_OUT_S = 15.0              # how long signing out of the second session may take
STOP_CONFIRM_S = 3.0
CLSID_RDP = "{A0C63C30-F08D-4AB4-907C-34905D770C7D}"
IID_DISPATCH = "{00020400-0000-0000-C000-000000000046}"
IID_RDP_EXT = "{302D8188-0052-4807-806A-362B628F9AC5}"
TS_KEY = r"SYSTEM\CurrentControlSet\Services\TermService\Parameters"
TSC_KEY = r"SYSTEM\CurrentControlSet\Control\Terminal Server"
RDP_TCP_KEY = TSC_KEY + r"\WinStations\RDP-Tcp"
HELLO_KEY = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\PasswordLess\Device"
HELLO_VALUE = "DevicePasswordLessBuildVersion"      # 2 = Windows Hello only, 0 = password allowed
SERVICE_KEY = r"SYSTEM\CurrentControlSet\Services\TermService"
OUR_KEY = r"SOFTWARE\BenzMakro\BackgroundFisch"          # HKLM, admins only: what the admin step changed
NO_WINDOW = 0x08000000

if getattr(sys, "frozen", False):
    APP_DIR = Path(sys.executable).resolve().parent
else:
    APP_DIR = Path(__file__).resolve().parent
CONFIG_FILE = DATA / "config.json"                    # the same file as in macro.py
LOG_FILE = DATA / "background.log"
LOG_MAX = 1_000_000
ROOT = Path(os.environ.get("ProgramData") or r"C:\ProgramData") / "BenzMakro" / "background_fisch_en"
OTHER = [ROOT.with_name(n) for n in ("background", "background_fisch")]     # sister programs: one second session per account
PLACE = "16732694052"                                # Fisch

WORKER = False                                      # True in the headless copy inside the child session


# ------------------------------------------------------------------ small helpers
def me():
    return re.sub(r"[^\w.-]", "_", os.environ.get("USERDOMAIN", "") + "." + os.environ.get("USERNAME", ""))


def folder():
    return ROOT / me()


def size_of(cfg):
    s = (cfg or {}).get("bg_size")
    s = s if s in SIZES else DEFAULT_SIZE
    w, h = s.split("x")
    return int(w), int(h)


def command(*args):
    """This macro started again with args: the exe itself, or python + main.py from source."""
    if getattr(sys, "frozen", False):
        return [sys.executable] + list(args)
    return [sys.executable, str(Path(__file__).resolve().parent / "macro.py")] + list(args)


def build_id():
    cmd = command("--bg-worker")
    try:
        return [cmd, round(os.path.getmtime(cmd[0])) if getattr(sys, "frozen", False) else 0]
    except OSError:
        return [cmd, 0]


def clean_env():
    """A child process must unpack itself again, not reuse this one's PyInstaller folder."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(("_PYI_", "_MEIPASS"))}


def log(msg):
    """One [BACKGROUND] line in logs/background.log (bounded: one old file is kept)."""
    line = "%s [BACKGROUND] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        if LOG_FILE.exists() and LOG_FILE.stat().st_size > LOG_MAX:
            os.replace(LOG_FILE, LOG_FILE.with_suffix(".old.log"))
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass


def load_cfg():
    try:
        with CONFIG_FILE.open(encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def read(path):
    for i in range(4):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):          # is being replaced: try once more right away
            if i < 3:
                time.sleep(0.01)
    return {}


def ask(where):
    """want.json as a dict ({} once it is gone), or None when it could not be read just now (being rewritten)."""
    try:
        with open(Path(where) / "want.json", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None


def write(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    for i in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:             # antivirus or a reader holds it
            if i == 9:
                raise
            time.sleep(0.05)


def _num(value, default=0.0):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


# ------------------------------------------------------------------ processes and sessions
def session_of(pid):
    s = wintypes.DWORD()
    try:
        ok = ctypes.windll.kernel32.ProcessIdToSessionId(wintypes.DWORD(int(pid)), ctypes.byref(s))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return s.value if ok else None


def born(pid):
    """When that process started (seconds since 1601), or None."""
    try:
        k = ctypes.WinDLL("kernel32")
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000, False, int(pid))                 # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            t = [wintypes.FILETIME() for _ in range(4)]
            if not k.GetProcessTimes(ctypes.c_void_p(h), *[ctypes.byref(x) for x in t]):
                return None
            return ((t[0].dwHighDateTime << 32) | t[0].dwLowDateTime) / 1e7
        finally:
            k.CloseHandle(ctypes.c_void_p(h))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def outer_alive(want):
    """The macro that wrote want.json is still open: same pid and same start (a reused pid has another)."""
    b = born(want.get("pid"))
    return b is not None and abs(b - _num(want.get("born"), -9)) < 2


def end_process(pid):
    """Ends one process of this account (the worker after F2 went unanswered). True if Windows took it."""
    try:
        k = ctypes.WinDLL("kernel32")
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x0001, False, int(pid))                 # PROCESS_TERMINATE
        if not h:
            return False
        try:
            return bool(k.TerminateProcess(ctypes.c_void_p(h), 1))
        finally:
            k.CloseHandle(ctypes.c_void_p(h))
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def child_session():
    s = wintypes.ULONG()
    try:
        return s.value if ctypes.windll.wtsapi32.WTSGetChildSessionId(ctypes.byref(s)) else None
    except (AttributeError, OSError):
        return None


def cut_off():
    """No window shows this session any more: Roblox in here can't draw or take a click."""
    try:
        w = ctypes.windll.wtsapi32
        w.WTSQuerySessionInformationW.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_int,
                                                  ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)]
        buf, n = ctypes.c_void_p(), wintypes.DWORD()
        if not w.WTSQuerySessionInformationW(None, 0xFFFFFFFF, 8, ctypes.byref(buf), ctypes.byref(n)):
            return False
        state = ctypes.cast(buf, ctypes.POINTER(ctypes.c_int)).contents.value
        w.WTSFreeMemory(buf)
        return state == 4                                           # WTSDisconnected
    except (AttributeError, OSError):
        return False


# ------------------------------------------------------------------ folder ownership and lock
def _sid_text(psid):
    a, k = ctypes.WinDLL("advapi32"), ctypes.WinDLL("kernel32")
    s = ctypes.c_void_p()
    if not psid or not a.ConvertSidToStringSidW(ctypes.c_void_p(psid), ctypes.byref(s)):
        return None
    k.LocalFree.argtypes = [ctypes.c_void_p]
    try:
        return ctypes.wstring_at(s.value)
    finally:
        k.LocalFree(s)


def my_sid():
    try:
        a, k = ctypes.WinDLL("advapi32"), ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        tok, buf, n = ctypes.c_void_p(), ctypes.create_string_buffer(256), wintypes.DWORD()
        if not a.OpenProcessToken(ctypes.c_void_p(k.GetCurrentProcess()), 8, ctypes.byref(tok)):
            return None
        try:
            ok = a.GetTokenInformation(tok, 1, buf, 256, ctypes.byref(n))
        finally:
            k.CloseHandle(tok)
        return _sid_text(ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]) if ok else None
    except (AttributeError, OSError):
        return None


ADMINS = ("S-1-5-32-544", "S-1-5-18")                               # Administrators, SYSTEM


def owner_sid(path):
    try:
        owner, sd = ctypes.c_void_p(), ctypes.c_void_p()
        if ctypes.WinDLL("advapi32").GetNamedSecurityInfoW(ctypes.c_wchar_p(str(path)), 1, 1, ctypes.byref(owner),
                                                           None, None, None, ctypes.byref(sd)):
            return None
        k = ctypes.WinDLL("kernel32")
        k.LocalFree.argtypes = [ctypes.c_void_p]
        try:
            return _sid_text(owner.value)
        finally:
            k.LocalFree(sd)
    except (AttributeError, OSError):
        return None


def mine_folder(path):
    """Was that file or folder made by this account or an admin? Any account may create things under ProgramData."""
    who = owner_sid(path)
    if who is None:
        return not os.path.lexists(path) and hasattr(ctypes, "WinDLL")
    return who in (my_sid(),) + ADMINS


def lock_folder():
    """Only this account, Administrators and SYSTEM may use the folder; what anyone else left there is removed."""
    path = folder()
    path.mkdir(parents=True, exist_ok=True)
    mine = my_sid()
    if not mine:
        raise OSError("Windows did not tell which account this is")
    sddl = "D:P(A;OICI;FA;;;%s)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)" % mine
    a, k = ctypes.WinDLL("advapi32"), ctypes.WinDLL("kernel32")
    sd, dacl, has, dflt = ctypes.c_void_p(), ctypes.c_void_p(), wintypes.BOOL(), wintypes.BOOL()
    if not a.ConvertStringSecurityDescriptorToSecurityDescriptorW(ctypes.c_wchar_p(sddl), 1, ctypes.byref(sd), None):
        raise OSError("Windows would not build the folder rule")
    k.LocalFree.argtypes = [ctypes.c_void_p]
    try:
        a.GetSecurityDescriptorDacl(sd, ctypes.byref(has), ctypes.byref(dacl), ctypes.byref(dflt))
        a.SetNamedSecurityInfoW.argtypes = [ctypes.c_wchar_p, ctypes.c_int, wintypes.DWORD, ctypes.c_void_p,
                                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        err = a.SetNamedSecurityInfoW(str(path), 1, 0x80000004, None, None, dacl, None)
    finally:
        k.LocalFree(sd)
    if err:
        raise OSError("Windows would not close %s to other accounts (error %d)" % (path, err))
    ok = {mine, *ADMINS}
    for name in os.listdir(path):
        p = path / name
        st = os.lstat(p)
        link = stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & 0x400)
        is_dir = stat.S_ISDIR(st.st_mode)
        if not (link or is_dir or owner_sid(p) not in ok):
            continue
        if is_dir or os.path.isdir(p):
            os.rmdir(p)
        else:
            os.remove(p)


# ------------------------------------------------------------------ error catalog
# Each entry: four parts (what, causes, steps; the code is the fourth), and how it can be fixed:
# "admin" = macro fixes it with one Windows admin prompt, "restart" = a Windows restart, None = the user does it.
CATALOG = {
    "BG-EDITION": dict(fix=None, block=True, text=(
        "Background Mode needs Windows Pro or Enterprise. This PC runs Windows Home.",
        ["Windows Home cannot open a second, hidden session."],
        ["Upgrade Windows to Pro (Settings → System → Activation), or", "use a virtual machine or a second PC."])),
    "BG-PATCHED": dict(fix=None, block=True, text=(
        "Another program changed how Windows opens Remote Desktop sessions.",
        ["A Remote Desktop patch (e.g. RDPWrapKit or RDP Wrapper) is installed."],
        ["Remove the patch with its own uninstaller.", "Restart the PC.", "Press Start."])),
    "BG-CHILD": dict(fix="admin", block=True, text=(
        "A Windows setting that allows a second, hidden session is off.",
        ["It is off on every PC at first."],
        ["Press “Set up everything” and answer Yes in the Windows prompt.", "“Reset” puts it back."])),
    "BG-HELLO": dict(fix="admin", block=True, text=(
        "Windows only allows signing in with a PIN or your face.",
        ["“For improved security, only allow Windows Hello sign-in” is on."],
        ["Open Settings → Accounts → Sign-in options.", "Turn off “only allow Windows Hello sign-in”.", "Sign out and sign in once with your password."])),
    "BG-NOPASSWORD": dict(fix=None, block=False, text=(
        "Your Windows account has no password.",
        ["Without a password Windows usually opens no second session."],
        ["Settings → Accounts → Sign-in options → Password → Add.", "A local (offline) account with a password works too."])),
    "BG-WRONGPW": dict(fix=None, block=False, text=(
        "The saved password does not match.",
        ["The PIN was typed instead of the password.", "The password was changed."],
        ["Type the Microsoft account password (not the PIN) again and save it."])),
    "BG-SERVICE": dict(fix="admin", block=True, text=(
        "The Windows service “Remote Desktop Services” is not running.",
        ["It was disabled, or Windows is still starting."],
        ["Restart the PC.", "If it stays: open Services (Win+R, services.msc), “Remote Desktop Services” → Startup type “Manual” → Start."])),
    "BG-PORT": dict(fix="restart", block=True, text=(
        "The Remote Desktop service runs but takes no connection on this PC.",
        ["Windows needs a restart after it was switched on.", "Another port number is set.", "A firewall, VPN or antivirus blocks it.", "A group policy blocks it."],
        ["Restart the PC, then press Start.", "If it stays: check your security software."])),
    "BG-RDPOFF": dict(fix=None, block=False, text=(
        "Remote Desktop is off on this PC.",
        ["The connection failed with reason 516; this can be why."],
        ["Settings → System → Remote Desktop → turn on.", "Restart the PC.", "No firewall rule is opened; never forward the port on your router."])),
    "BG-RESTART": dict(fix="restart", block=True, text=(
        "Windows is waiting for a restart.",
        ["An update or a changed setting needs it."],
        ["Save your work and restart the PC.", "Then press Start."])),
    "BG-STORE": dict(fix=None, block=True, text=(
        "Only the Microsoft Store version of Roblox is installed.",
        ["The Store version cannot be started from the link."],
        ["Install Roblox from roblox.com/download.", "Sign in once, then press Start."])),
    "BG-NOROBLOX": dict(fix=None, block=True, text=(
        "Roblox is not installed.", ["Roblox was never installed from roblox.com."],
        ["Install Roblox from roblox.com/download.", "Sign in once, then press Start."])),
    "BG-OTHER": dict(fix=None, block=True, text=(
        "Another macro is using the second session.",
        ["Windows allows one second session per account."],
        ["Turn Background Mode off there, then press Start here."])),
    "BG-CONFLICT": dict(fix=None, block=True, text=(
        "Roblox is open on your normal desktop.",
        ["One Roblox account can play one game at a time."],
        ["Close Roblox on your normal desktop.", "Then press Start."])),
    "BG-DISK": dict(fix=None, block=False, text=(
        "The drive is low on free space.", ["Less than 2 GB free."], ["Delete files or empty the recycle bin."])),
    "BG-RAM": dict(fix=None, block=False, text=(
        "Little memory is free.", ["Less than 2 GB free; a second session with Roblox needs a lot."],
        ["Close other programs.", "Choose the 1280x720 window size."])),
    "BG-UAC": dict(fix=None, block=False, text=(
        "The Windows prompt was declined.", ["“No” was pressed or the prompt was closed."],
        ["Press “Set up everything” again and answer Yes.", "“Reset” undoes the change."])),
    "BG-0516": dict(fix=None, block=False, text=(
        "Remote Desktop did not answer on this PC (reason 516).",
        ["Windows needs a restart.", "Remote Desktop is off.", "Security software blocks the connection."],
        ["Press “Set up everything”.", "Restart the PC."])),
    "BG-0264": dict(fix=None, block=False, text=(
        "The connection took too long (reason 264).", ["The PC is busy.", "Security software slows the connection."],
        ["Close other programs.", "Press Start again."])),
    "BG-2055": dict(fix=None, block=False, text=(
        "Windows refused the password (reason 2055).", ["The saved password is wrong or outdated."],
        ["Type the password again and save it."])),
    "BG-2308": dict(fix=None, block=False, text=(
        "The connection dropped (reason 2308).", ["Network or graphics driver problem.", "Power saving stepped in."],
        ["Press Start again.", "Power options: no sleep while it runs."])),
    "BG-3": dict(fix=None, block=False, text=(
        "Windows ended the second session (reason 3).",
        ["Sign-out by the system or a policy.", "Sleep or hibernate."],
        ["Turn sleep off while it runs (Settings → System → Power & sleep).", "Press Start again."])),
    "BG-0": dict(fix=None, block=False, text=(
        "The connection ended without a specific reason.", ["Windows gave no reason."],
        ["Copy diagnostics and look at the event log entry (TerminalServices-RDPClient, event 1026).", "Press Start again."])),
    "BG-WORKER": dict(fix=None, block=False, text=(
        "The second session is open, but the macro did not start in it.",
        ["The EXE is in Downloads or a path with special characters.", "Antivirus or the downloaded-file block.", "The sign-in task is missing."],
        ["Move the EXE to a simple folder (e.g. C:\\BenzFisch).", "Right-click → Properties → tick “Unblock”.", "Add an antivirus exception.", "Press Stop, then Start."])),
    "BG-ROBLOXSTART": dict(fix=None, block=False, text=(
        "The macro runs in the second session, but Roblox did not appear.",
        ["The first start is slow.", "Roblox is updating.", "Roblox is not signed in there.", "Graphics problem in the remote session."],
        ["Press “Show window” and look.", "If needed, sign in to Roblox there once."])),
    "BG-DISCONNECTED": dict(fix=None, block=False, text=(
        "The Roblox window was disconnected; Roblox cannot draw in there.",
        ["The window was closed or the connection dropped."],
        ["Press “Show window”.", "Then press Start."])),
    "BG-POLICY": dict(fix=None, block=True, text=(
        "A policy on this PC blocks Background Mode.", ["Company or school PC."],
        ["The macro cannot change this; ask your administrator."])),
}
DISCONNECT_CODES = {516: "BG-0516", 264: "BG-0264", 2055: "BG-2055", 2308: "BG-2308", 3: "BG-3", 0: "BG-0"}


def message(code):
    """The four-part message for one code: what, causes, steps, code."""
    entry = CATALOG[code]
    what, causes, steps = entry["text"]
    return {"code": code, "what": what, "causes": list(causes), "steps": list(steps), "fix": entry["fix"],
            "block": entry["block"]}


# ------------------------------------------------------------------ Windows facts and checks
def _reg(path, name, root=None):
    import winreg
    try:
        with winreg.OpenKey(root if root is not None else winreg.HKEY_LOCAL_MACHINE, path) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def _reg_exists(path):
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path):
            return True
    except OSError:
        return False


def roblox_exe():
    local = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
    base = Path(local) / "Roblox" / "Versions"
    found = list(base.glob("*/RobloxPlayerBeta.exe")) if base.exists() else []
    return str(max(found, key=os.path.getmtime)) if found else None


def roblox_store():
    local = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
    return any((Path(local) / "Packages").glob("ROBLOXCORPORATION.ROBLOX_*"))


def service_running(name="TermService"):
    try:
        out = subprocess.run(["sc", "query", name], capture_output=True, text=True, timeout=5,
                             creationflags=NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return "RUNNING" in out


def port_listening(port):
    for host in ("127.0.0.1", "::1"):
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            continue
    return False


def free_ram():
    class Mem(ctypes.Structure):
        _fields_ = [("n", wintypes.DWORD), ("load", wintypes.DWORD), ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong), ("pt", ctypes.c_ulonglong), ("pa", ctypes.c_ulonglong),
                    ("vt", ctypes.c_ulonglong), ("va", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
    m = Mem()
    m.n = ctypes.sizeof(Mem)
    try:
        return m.avail if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None
    except (AttributeError, OSError):
        return None


def image_of(pid):
    """Full path of the program with this process id, "" if Windows does not tell."""
    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = ctypes.c_void_p
    h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    try:
        n, name = wintypes.DWORD(1024), ctypes.create_unicode_buffer(1024)
        return name.value if k.QueryFullProcessImageNameW(ctypes.c_void_p(h), 0, name, ctypes.byref(n)) else ""
    finally:
        k.CloseHandle(ctypes.c_void_p(h))


def other_benz():
    """Is the background mode of a sister program running? Its session must not be signed out."""
    for where in (p / me() for p in OTHER):
        if time.time() - _num(read(where / "status.json").get("at")) < STALE_S:
            return True
        d = read(where / "host.json")
        b = born(d["pid"]) if d.get("pid") else None
        if b is not None and abs(b - _num(d.get("born"), -9)) < 2:
            return True
    return False


def facts():
    """What decides whether Background Mode can run here. Never raises."""
    f = {"edition": "", "child_on": None, "stock_dll": True, "hello_only": False, "pin": False, "rdp_off": False,
         "service": None, "port": 3389, "listening": None, "restart": False, "roblox": False, "store": False,
         "free_disk": None, "free_ram": None, "build": "", "changed": False}
    try:
        f["edition"] = _reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "EditionID") or ""
        f["build"] = str(_reg(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "CurrentBuild") or "")
        dll = _reg(TS_KEY, "ServiceDll")
        f["stock_dll"] = not dll or ntpath.basename(str(dll)).lower() == "termsrv.dll"
        f["hello_only"] = _reg(HELLO_KEY, HELLO_VALUE) == 2
        f["pin"] = str(_reg(r"SOFTWARE\Microsoft\Windows\CurrentVersion\Authentication\LogonUI",
                            "LastLoggedOnProvider")).upper() == "{D6886603-9D2F-4EB2-B667-1971041FA96B}"
        f["rdp_off"] = _reg(TSC_KEY, "fDenyTSConnections") == 1
        port = _reg(RDP_TCP_KEY, "PortNumber")
        f["port"] = port if isinstance(port, int) and 0 < port < 65536 else 3389
        f["restart"] = (_reg_exists(r"SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending")
                        or _reg_exists(r"SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired"))
        f["changed"] = changed()
        on = wintypes.BOOL()
        if ctypes.windll.wtsapi32.WTSIsChildSessionsEnabled(ctypes.byref(on)):
            f["child_on"] = bool(on.value)
        f["service"] = service_running()
        f["listening"] = port_listening(f["port"])
        f["roblox"] = roblox_exe() is not None
        f["store"] = roblox_store()
        import shutil
        f["free_disk"] = shutil.disk_usage(str(APP_DIR)).free
        f["free_ram"] = free_ram()
    except Exception:
        pass
    return f


def issues(cfg, f, last_disconnect=None, conflict=False):
    """Codes that are not fine yet, most important first. Blocking ones stop Start."""
    out = []
    ed = (f.get("edition") or "").lower()
    if ed.startswith("core"):
        return ["BG-EDITION"]
    if not f.get("stock_dll", True):
        out.append("BG-PATCHED")
    if f.get("restart"):
        out.append("BG-RESTART")
    if f.get("child_on") is False:
        out.append("BG-CHILD")
    if f.get("hello_only"):
        out.append("BG-HELLO")
    if f.get("service") is False:
        out.append("BG-SERVICE")
    if not f.get("roblox"):
        out.append("BG-STORE" if f.get("store") else "BG-NOROBLOX")
    if other_benz():
        out.append("BG-OTHER")
    if conflict:
        out.append("BG-CONFLICT")
    if last_disconnect == 516:
        out.append("BG-0516")
        if f.get("rdp_off"):
            out.append("BG-RDPOFF")
        elif f.get("service") and f.get("listening") is False:
            out.append("BG-PORT")
    elif last_disconnect in DISCONNECT_CODES:
        out.append(DISCONNECT_CODES[last_disconnect])
    pw = (cfg or {}).get("bg_pw") or ""
    if pw and password_ok(os.environ.get("USERNAME", ""), unprotect(pw)) is False:
        out.append("BG-WRONGPW")
    disk, ram = f.get("free_disk"), f.get("free_ram")
    if isinstance(disk, int) and disk < 2 * 1024 ** 3:
        out.append("BG-DISK")
    if isinstance(ram, int) and ram < 2 * 1024 ** 3:
        out.append("BG-RAM")
    return out


def facts_line(f):
    """One log line on this PC's setup; no names, links or passwords."""
    keys = ("edition", "build", "child_on", "stock_dll", "hello_only", "pin", "rdp_off", "service", "port",
            "listening", "restart", "roblox", "store", "changed")
    return "check " + " ".join("%s=%s" % (k, f.get(k)) for k in keys)


# ------------------------------------------------------------------ password (Windows' own per-account encryption)
class _Blob(ctypes.Structure):
    _fields_ = [("n", wintypes.DWORD), ("p", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data, enc):
    c = ctypes.windll.crypt32
    buf = ctypes.create_string_buffer(data, len(data))
    src, dst = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), _Blob()
    fn = c.CryptProtectData if enc else c.CryptUnprotectData
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise OSError("Windows could not %s the password" % ("lock" if enc else "open"))
    try:
        return ctypes.string_at(dst.p, dst.n)
    finally:
        ctypes.windll.kernel32.LocalFree(dst.p)


def protect(text):
    return base64.b64encode(_dpapi(text.encode("utf-16-le"), True)).decode() if text else ""


def unprotect(blob):
    try:
        return _dpapi(base64.b64decode(blob), False).decode("utf-16-le") if blob else ""
    except Exception:
        return ""


_CHECKED = {}


def _sign_in(name, text):
    """0 when Windows takes this name and password (a network sign-in, like Remote Desktop's), else its error."""
    name = (name or "").strip()
    if name.lower().startswith("microsoftaccount\\"):
        name = name.split("\\", 1)[1]
    user, dom = name.split("\\", 1)[::-1] if "\\" in name else (name, None if "@" in name else ".")
    a = ctypes.WinDLL("advapi32", use_last_error=True)
    tok = wintypes.HANDLE()
    if a.LogonUserW(user, dom, text, 3, 0, ctypes.byref(tok)):
        ctypes.windll.kernel32.CloseHandle(tok)
        return 0
    return ctypes.get_last_error()


def microsoft_mail():
    """E-mail address if this Windows account is a Microsoft account. Stays on the PC, never goes into the log."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\IdentityCRL\UserExtendedProperties") as k:
            name = winreg.EnumKey(k, 0)
            return name if "@" in name else ""
    except OSError:
        return ""


def _sign_in_online(mail, text):
    """Sign in to the Microsoft account like `runas`. After that Windows knows the password even if the user has only
    signed in with PIN or face on this PC so far."""
    a = ctypes.WinDLL("advapi32", use_last_error=True)
    tok = wintypes.HANDLE()
    if a.LogonUserW(mail, "MicrosoftAccount", text, 2, 0, ctypes.byref(tok)):
        ctypes.windll.kernel32.CloseHandle(tok)
        return 0
    return ctypes.get_last_error()


def change_password(old, new):
    """Change the password of the own local account (as in the Settings, without admin rights). 0 = it worked."""
    n = ctypes.windll.netapi32.NetUserChangePassword
    n.argtypes, n.restype = [wintypes.LPCWSTR] * 4, wintypes.DWORD
    err = n(os.environ.get("COMPUTERNAME"), os.environ.get("USERNAME", ""), old, new)
    _CHECKED.clear()
    log("password_changed ok=%s err=%s" % (str(err == 0).lower(), err))
    return err


def password_ok(name, text):
    """True/False, or None when Windows can't tell. Each answer is kept: repeated wrong sign-ins lock accounts."""
    key = (name.lower(), hashlib.sha256(text.encode("utf-8")).hexdigest())
    if key not in _CHECKED:
        err = _sign_in(name, text)
        mail = microsoft_mail() if err == 1326 and text else ""
        if mail:
            err = _sign_in_online(mail, text)
        _CHECKED[key] = True if err == 0 else False if err == 1326 else None
    return _CHECKED[key]


def no_password(name):
    key = (name.lower(), None)
    if key not in _CHECKED:
        _CHECKED[key] = _sign_in(name, "") in (0, 1327)            # 1327: a blank password is refused
    return _CHECKED[key]


# ------------------------------------------------------------------ admin step (runs elevated: --bg-admin VERB)
ADMIN_VERBS = ("enable", "disable", "status", "rdp")


def _keep(name, value):
    """Remember the old value once so that "Reset" restores exactly that one."""
    import winreg
    if _reg(OUR_KEY, name) is None:
        with winreg.CreateKeyEx(winreg.HKEY_LOCAL_MACHINE, OUR_KEY, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, name, 0, winreg.REG_DWORD, int(value))


def _set(path, name, value):
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, name, 0, winreg.REG_DWORD, int(value))


def _sc(*args):
    exe = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "sc.exe")
    return subprocess.run([exe, *args], capture_output=True, creationflags=NO_WINDOW).returncode


def changed():
    """Has the macro changed anything in Windows that is not reset yet?"""
    return _reg_exists(OUR_KEY)


def admin(verb):
    """Machine-wide switches, as admin. Fixed verbs only; nothing is read from user-writable files.
    enable: allow a second session, allow signing in with a password besides PIN and face, start the service "Remote
    Desktop Services" (and enable it if it was disabled)
    rdp: turn on Remote Desktop (only if the connection fails otherwise; the firewall is not changed)
    disable: everything back to the remembered old values"""
    import winreg
    if verb not in ADMIN_VERBS:
        return 2
    w = ctypes.windll.wtsapi32
    if verb == "status":
        return 0
    try:
        if verb == "enable":
            if _reg(HELLO_KEY, HELLO_VALUE) == 2:
                _keep("HelloOnly", 2)
                _set(HELLO_KEY, HELLO_VALUE, 0)
            if _reg(SERVICE_KEY, "Start") == 4:
                _keep("ServiceStart", 4)
                _sc("config", "TermService", "start=", "demand")
            if not service_running():
                _sc("start", "TermService")
            on = wintypes.BOOL()
            was = bool(on.value) if w.WTSIsChildSessionsEnabled(ctypes.byref(on)) else False
            if was:
                return 0
            _keep("ChildSessions", 0)
            return 0 if w.WTSEnableChildSessions(True) else 1
        if verb == "rdp":
            if _reg(TSC_KEY, "fDenyTSConnections") == 1:
                _keep("RdpOff", 1)
                _set(TSC_KEY, "fDenyTSConnections", 0)
            return 0
        ok = True
        child, rdp, service, hello = (_reg(OUR_KEY, n) for n in ("ChildSessions", "RdpOff", "ServiceStart", "HelloOnly"))
        if child is not None:
            ok = bool(w.WTSEnableChildSessions(bool(child)))
        if rdp is not None:
            _set(TSC_KEY, "fDenyTSConnections", rdp)
        if hello is not None:
            _set(HELLO_KEY, HELLO_VALUE, hello)
        if service == 4:
            ok = _sc("config", "TermService", "start=", "disabled") == 0 and ok
        if ok and _reg_exists(OUR_KEY):
            winreg.DeleteKey(winreg.HKEY_LOCAL_MACHINE, OUR_KEY)
        return 0 if ok else 1
    except OSError:
        return 1


class _ExecInfo(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND),
                ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]


def elevate(verb, wait_s=120):
    """Run this macro as admin with one verb (Windows shows its own prompt). True once done, False if refused."""
    if verb not in ADMIN_VERBS:
        raise ValueError(verb)
    cmd = command("--bg-admin", verb)
    info = _ExecInfo(cbSize=ctypes.sizeof(_ExecInfo), fMask=0x40, lpVerb="runas", lpFile=cmd[0],
                     lpParameters=subprocess.list2cmdline(cmd[1:]), nShow=0)
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(info)) or not info.hProcess:
        return False
    k = ctypes.windll.kernel32
    k.WaitForSingleObject(wintypes.HANDLE(info.hProcess), int(wait_s * 1000))
    k.CloseHandle(wintypes.HANDLE(info.hProcess))
    return True


# ------------------------------------------------------------------ sign-in task that starts the worker
def task():
    return "Benz Fisch Background " + me()


TASK_XML = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
<Triggers><LogonTrigger><UserId>%(who)s</UserId></LogonTrigger></Triggers>
<Principals><Principal id="Author"><UserId>%(who)s</UserId><LogonType>InteractiveToken</LogonType></Principal></Principals>
<Settings><MultipleInstancesPolicy>Parallel</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><ExecutionTimeLimit>PT0S</ExecutionTimeLimit><Priority>4</Priority></Settings>
<Actions Context="Author"><Exec><Command>%(exe)s</Command><Arguments>%(args)s</Arguments></Exec></Actions>
</Task>"""


def arm(on=True):
    """The worker starts at every sign-in of this account while the mode is on, and leaves at once outside the
    background session. Off removes the task."""
    import tempfile
    from xml.sax.saxutils import escape
    hide = {"creationflags": NO_WINDOW, "capture_output": True}
    _TASK_CACHE[0] = 0.0
    if not on:
        subprocess.run(["schtasks", "/delete", "/tn", task(), "/f"], **hide)
        return
    cmd = command("--bg-worker")
    who = ntpath.join(os.environ.get("USERDOMAIN", ""), os.environ.get("USERNAME", ""))
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-16") as f:
        f.write(TASK_XML % {"who": escape(who), "exe": escape(cmd[0]), "args": escape(subprocess.list2cmdline(cmd[1:]))})
    try:
        r = subprocess.run(["schtasks", "/create", "/tn", task(), "/xml", f.name, "/f"], **hide)
    finally:
        os.remove(f.name)
    if r.returncode:
        raise OSError("Windows would not add the sign-in task: %s" % (r.stderr or r.stdout).decode("mbcs", "replace").strip())


_TASK_CACHE = [0.0, False]


def task_exists(max_age=30.0):
    """Is the sign-in task there? Asked every second by the GUI, so Windows is asked at most every 30 s."""
    if time.time() - _TASK_CACHE[0] < max_age:
        return _TASK_CACHE[1]
    _TASK_CACHE[:] = [time.time(), _task_exists()]
    return _TASK_CACHE[1]


def _task_exists():
    try:
        r = subprocess.run(["schtasks", "/query", "/tn", task()], capture_output=True, creationflags=NO_WINDOW, timeout=10)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def quiet_startup(session):
    """Once that session's sign-in has begun, tell Explorer its startup apps already ran, so only Roblox opens."""
    a = ctypes.windll.advapi32
    base = ntpath.join("Software", "Microsoft", "Windows", "CurrentVersion", "Explorer", "SessionInfo", str(session), "")
    key = wintypes.HKEY()
    if a.RegOpenKeyExW(wintypes.HKEY(0x80000001), base + "UserInitHasBeenRun", 0, 0x20019, ctypes.byref(key)):
        return False
    a.RegCloseKey(key)
    for name in ("RunStuffHasBeenRun", "StartupHasBeenRun"):
        if not a.RegCreateKeyExW(wintypes.HKEY(0x80000001), base + name, 0, None, 1, 0x20006, None, ctypes.byref(key), None):
            a.RegCloseKey(key)
    return True


RUN_KEY = ntpath.join("Software", "Microsoft", "Windows", "CurrentVersion", "Run")
APPROVED_KEY = ntpath.join("Software", "Microsoft", "Windows", "CurrentVersion", "Explorer", "StartupApproved", "Run")
AUTORUN_MARK = ntpath.join("Software", "BenzMakro", "Background")      # HKCU: what each entry was before we held it
AUTORUN_DISABLED = bytes([3]) + bytes(11)                               # what Task Manager writes for "Disabled"
AUTORUN_HOLD_S = 90.0           # Windows starts autostart programs only some time after signing in. Releasing them earlier
                                # (after 11 s) let Steam, Voicemod and Wallpaper Engine start after all


def _run_names():
    """Names of this account's Run entries (Steam, Discord, Roblox tray ...)."""
    import winreg
    names = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            for i in range(256):
                try:
                    names.append(winreg.EnumValue(k, i)[0])
                except OSError:
                    break
    except OSError:
        pass
    return names


def hold_autostart():
    """Mark this account's Run entries as disabled (the switch Task Manager's Startup tab uses; this user only, no
    admin) while the second session signs in, so Steam, Discord & co. do not start a second time there. Live
    2026-12-08/09: every Background Mode start was followed 30-40 s later by Steam's own restart ("-silent" = its Run
    entry), and a Roblox tray process already ran in the session before macro opened Roblox; quiet_startup() above did
    not prevent that. What each entry was is kept under HKCU\Software\BenzMakro and put back by release_autostart().
    True if held."""
    import winreg
    if _autostart_mark() is not None:
        return True
    names = _run_names()
    if not names:
        return False
    was = {}
    try:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, APPROVED_KEY) as k:
                for n in names:
                    try:
                        was[n] = winreg.QueryValueEx(k, n)[0].hex()
                    except OSError:
                        was[n] = None
        except OSError:
            was = {n: None for n in names}
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, AUTORUN_MARK, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, "AutorunWas", 0, winreg.REG_SZ, json.dumps({"at": time.time(), "what": was}))
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, APPROVED_KEY, 0, winreg.KEY_SET_VALUE) as k:
            for n in names:
                winreg.SetValueEx(k, n, 0, winreg.REG_BINARY, AUTORUN_DISABLED)
    except OSError as e:
        log("WARN autostart_hold_failed type=%s" % type(e).__name__)
        release_autostart()
        return False
    log("autostart_held entries=%d" % len(names))
    return True


def _autostart_mark():
    """(what each entry was, when held) from our marker, or None."""
    import winreg
    raw = _reg(AUTORUN_MARK, "AutorunWas", winreg.HKEY_CURRENT_USER)
    try:
        d = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("what"), dict):
        return None
    return d["what"], _num(d.get("at"), 0.0)


def release_autostart(older_than=0.0):
    """Put every Run entry back as it was before hold_autostart(). With `older_than`, only a hold at least that many
    seconds old (a viewer that died; never one that is still starting). True if something was restored."""
    import winreg
    mark = _autostart_mark()
    if mark is None:
        return False
    was, at = mark
    if older_than and time.time() - at < older_than:
        return False
    try:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, APPROVED_KEY, 0, winreg.KEY_SET_VALUE) as k:
            for n, before in was.items():
                if before is None:
                    try:
                        winreg.DeleteValue(k, n)
                    except FileNotFoundError:
                        pass
                else:
                    winreg.SetValueEx(k, n, 0, winreg.REG_BINARY, bytes.fromhex(before))
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, AUTORUN_MARK, 0, winreg.KEY_SET_VALUE) as k:
            winreg.DeleteValue(k, "AutorunWas")
    except (OSError, ValueError, TypeError) as e:
        log("WARN autostart_release_failed type=%s" % type(e).__name__)
        return False
    log("autostart_released entries=%d" % len(was))
    return True


# A minimized Remote Desktop client tells the other session to stop drawing, and input there then fails (live
# 2026-12-12 19:40-20:01: roblox_in_front=false, key presses refused). This client setting of the account keeps it
# drawing. HKCU only, no admin; the value it had is kept and put back when the mode is turned off.
CLIENT_KEY = ntpath.join("Software", "Microsoft", "Terminal Server Client")
TSC_VALUE = "RemoteDesktop_SuppressWhenMinimized"
TSC_KEEP_DRAWING = 2
TSC_MARK = "SuppressWas"        # in AUTORUN_MARK


def hold_minimized_drawing():
    """True if the setting is in place."""
    import winreg
    try:
        if _reg(AUTORUN_MARK, TSC_MARK, winreg.HKEY_CURRENT_USER) is None:     # never record our own 2 as "before"
            was = _reg(CLIENT_KEY, TSC_VALUE, winreg.HKEY_CURRENT_USER)
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, AUTORUN_MARK, 0, winreg.KEY_SET_VALUE) as k:
                winreg.SetValueEx(k, TSC_MARK, 0, winreg.REG_SZ, json.dumps({"what": was}))
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, CLIENT_KEY, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, TSC_VALUE, 0, winreg.REG_DWORD, TSC_KEEP_DRAWING)
    except OSError as e:
        log("WARN minimized_drawing_failed type=%s" % type(e).__name__)
        return False
    log("minimized_drawing_on")
    return True


def release_minimized_drawing():
    """Put the client setting back as it was before hold_minimized_drawing(). True if something was restored."""
    import winreg
    raw = _reg(AUTORUN_MARK, TSC_MARK, winreg.HKEY_CURRENT_USER)
    if raw is None:
        return False
    try:
        was = json.loads(raw).get("what")
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, CLIENT_KEY, 0, winreg.KEY_SET_VALUE) as k:
            if was is None:
                try:
                    winreg.DeleteValue(k, TSC_VALUE)
                except FileNotFoundError:
                    pass
            else:
                winreg.SetValueEx(k, TSC_VALUE, 0, winreg.REG_DWORD, int(was))
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, AUTORUN_MARK, 0, winreg.KEY_SET_VALUE) as k:
            winreg.DeleteValue(k, TSC_MARK)
    except (OSError, ValueError, TypeError, AttributeError) as e:
        log("WARN minimized_drawing_release_failed type=%s" % type(e).__name__)
        return False
    log("minimized_drawing_restored")
    return True


# ------------------------------------------------------------------ outer side: IPC and status
def send(do):
    if do not in ("start", "stop", "shot"):
        raise ValueError(do)
    path = folder() / "cmd.json"
    n = _num(read(path).get("n"), 0) + 1
    write(path, {"n": n, "do": do, "at": time.time()})


def worker_status():
    d = read(folder() / "status.json")
    return d if time.time() - _num(d.get("at")) < STALE_S else {}


def host_status():
    d = read(folder() / "host.json")
    pid = d.get("pid")
    if not pid or born(pid) is None or abs(born(pid) - _num(d.get("born"), -9)) >= 2:
        return {}
    return d


def want(cfg):
    """Ask for the session (the viewer and the worker look for this file)."""
    if not mine_folder(folder()):
        raise OSError("another Windows account made %s. Delete that folder and press Start again" % folder())
    lock_folder()
    path = folder() / "want.json"
    old = read(path)
    at = old["at"] if old.get("pid") == os.getpid() and old.get("at") else time.time()
    write(path, {"pid": os.getpid(), "born": born(os.getpid()), "session": session_of(os.getpid()),
                 "build": build_id(), "at": at})


def open_viewer(cfg):
    """Start the viewer window, or bring it back if the user put it away."""
    want(cfg)
    arm(True)
    hold_minimized_drawing()                               # before the viewer connects
    h = host_status()
    if not h:
        w, ht = size_of(cfg)
        subprocess.Popen(command("--bg-host", str(w), str(ht)), env=clean_env(), close_fds=True)
        log("viewer_start size=%dx%d" % (w, ht))
    elif h.get("hwnd"):
        u = ctypes.windll.user32
        u.ShowWindow(int(h["hwnd"]), 9)                     # SW_RESTORE
        u.SetForegroundWindow(int(h["hwnd"]))


def wait_connected(wait_s=CONNECT_WAIT_S, halt=lambda: False):
    end, st = time.time() + wait_s, ""
    while time.time() < end and not halt():
        st = host_status().get("state", "")
        if st and st not in ("starting", "connecting", "password", "closing"):
            break
        time.sleep(0.5)
    return st


def sign_out_leftover(why):
    """Sign the child session out when no macro answers in it (a worker that was ended never signs out itself; the
    next viewer then reconnected to that session, no logon ran, no worker started: BG-WORKER, live 2026-12-08)."""
    old = child_session()
    if old is None or worker_status():
        return None
    try:
        ok = bool(ctypes.windll.wtsapi32.WTSLogoffSession(None, old, False))
    except (AttributeError, OSError):
        ok = False
    log("leftover_signed_out session=%s ok=%s why=%s" % (old, str(ok).lower(), why))
    return old if ok else None


def closing():
    """Is the second session signing out right now?"""
    return host_status().get("state") == "closing"


def cpu_times():
    """{pid: (name, start, seconds in total, of these in the Windows kernel)} of all programs Windows shows us."""
    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = ctypes.c_void_p
    pids, used = (wintypes.DWORD * 4096)(), wintypes.DWORD()
    if not k.K32EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(used)):
        return {}
    out = {}
    for pid in pids[:used.value // 4]:
        h = k.OpenProcess(0x1000, False, pid) if pid else None      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            continue
        h = ctypes.c_void_p(h)
        t = [wintypes.FILETIME() for _ in range(4)]
        name, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
        if k.GetProcessTimes(h, *[ctypes.byref(x) for x in t]) and k.QueryFullProcessImageNameW(h, 0, name, ctypes.byref(n)):
            start, _, kernel, user = [((x.dwHighDateTime << 32) | x.dwLowDateTime) / 1e7 for x in t]
            out[pid] = ntpath.splitext(ntpath.basename(name.value))[0], start, kernel + user, kernel
        k.CloseHandle(h)
    return out


def load_now(seconds=1.5):
    """{(pid, start): (name, cores in use, share in the Windows kernel)} for the next seconds."""
    a, t = cpu_times(), time.perf_counter()
    time.sleep(seconds)
    b, t = cpu_times(), time.perf_counter() - t
    out = {}
    for pid, (name, start, total, kernel) in b.items():
        if pid in a and a[pid][1] == start:
            used = total - a[pid][2]
            out[pid, start] = name, used / t, (kernel - a[pid][3]) / used if used > 0 else 0.0
    return out


def hung(before, after):
    """Programs that have been stuck in an endless loop in the graphics driver since `before`: quiet before, now a whole
    core all the time and almost only in the Windows kernel. Games and browsers do their own calculations and are not
    affected."""
    return sorted({name for key, (name, cores, kernel) in after.items()
                   if key in before and before[key][1] < 0.4 and 0.8 < cores < 1.3 and kernel > 0.7})


def after_close(before):
    """After the second session has signed out, check whether another program is stuck because of it."""
    end = time.time() + SIGN_OUT_S + 10
    while (host_status() or child_session() is not None) and time.time() < end:
        time.sleep(0.5)
    time.sleep(4)
    names = hung(before, load_now(3.0))
    log("after_close hung=%s" % (",".join(names) or "none"))
    return names


def close_all():
    """Mode off: the worker stops, closes Roblox and signs its session out; the viewer closes; the task goes.
    With no live worker the session is signed out from here."""
    try:
        os.remove(folder() / "want.json")
    except OSError:
        pass
    if not other_benz():                       # otherwise the session of Benz Makro Experimental would be signed out
        sign_out_leftover("close_all")
    release_autostart()
    release_minimized_drawing()
    try:
        arm(False)
    except OSError:
        pass
    log("close_all")


def pending_start(st):
    """Start was sent, but the macro in the second session has not read it yet (up to about 1 s)."""
    cmd = read(folder() / "cmd.json")
    return bool(st) and cmd.get("do") == "start" and cmd.get("n") != st.get("seen") \
        and time.time() - _num(cmd.get("at")) < 10


def viewer_text(now, asks, stuck, st):
    """The line the Roblox window shows while the session itself is hidden."""
    if now != 1:
        return "Windows asks for your PIN or password here once." if asks else "Connecting…"
    if stuck:
        return "The macro did not start in the second session (BG-WORKER). Press Stop, then Start."
    if not st:
        return "Starting in the second session… (about 1 minute)"
    if st.get("error"):
        return "Roblox could not be opened (%s). See the macro window." % st["error"]
    if st.get("launching"):
        return "Roblox starts by itself, please wait (no F1 needed)…"
    if st.get("need_click"):
        return "Roblox is open: go to your fishing spot, then press F1 once."
    if not st.get("obeyed") or pending_start(st):
        return "Roblox will start by itself. If not: F1."
    return "Ready. Press Start (F1) in the macro window, then Roblox opens here."


def summary(cfg):
    """What the outer GUI shows: one status word, a line, the worker's phase and new log lines."""
    release_autostart(older_than=AUTORUN_HOLD_S * 2)         # a viewer that died left the hold on
    on = (cfg or {}).get("bg_on") is True
    if not on:
        return {"on": False, "state": "off", "line": "Off", "running": False}
    st, h = worker_status(), host_status()
    hstate = h.get("state", "")
    code = None
    if hstate.startswith("closed"):
        m = re.search(r"reason (\d+)", hstate)
        code = DISCONNECT_CODES.get(int(m.group(1))) if m else None
    if st.get("running"):
        state, line = "running", "Running" + (" · " + st["phase"] if st.get("phase") else "")
    elif st and st.get("error"):
        state, line, code = "error", "Error (%s)" % st["error"], st["error"]
    elif st and st.get("launching"):
        state, line = "starting", "Roblox starts by itself, please wait (no F1 needed)"
    elif pending_start(st):
        state, line = "starting", "Started, one moment …"
    elif st and st.get("need_click"):
        state, line = "ready", "Roblox is open: go to your fishing spot there, then press F1 once"
    elif st:
        state, line = "ready", "Ready, not running" if st.get("roblox") or st.get("open") else "Ready: Start (F1) opens Roblox"
    elif hstate == "connected" and time.time() - _num(h.get("connected_at"), time.time()) > NO_WORKER_S:
        state, line, code = "error", "Error (BG-WORKER)", "BG-WORKER"
    elif hstate == "connected":
        state, line = "starting", "Starting in the second session (about 1 minute)"
    elif hstate in ("starting", "connecting"):
        state, line = "connecting", "Connecting…"
    elif hstate == "password":
        state, line = "connecting", "Windows asks for your PIN or password once in the Roblox window"
    elif hstate.startswith("error") or code:
        state, line = "error", "Error (%s)" % (code or "BG-0")
    else:
        state, line = "notrunning", "Ready: Start (F1) opens Roblox in its own window"
    return {"on": True, "state": state, "line": line, "running": bool(st.get("running")), "code": code,
            "phase": st.get("phase", ""), "roblox": bool(st.get("roblox")), "viewer": hstate,
            "logs": st.get("logs", []) if isinstance(st.get("logs"), list) else [], "log_n": _num(st.get("log_n"), 0),
            "worker_pid": st.get("pid")}


def roblox_here():
    """Roblox windows open in this (the user's) session."""
    u = ctypes.windll.user32
    mine, found = session_of(os.getpid()), []
    WNDENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def each(hwnd, _):
        n = u.GetWindowTextLengthW(hwnd)
        if n and u.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            if buf.value.strip().lower() == "roblox":
                pid = wintypes.DWORD()
                u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if session_of(pid.value) == mine:
                    found.append(hwnd)
        return True
    try:
        u.EnumWindows(WNDENUM(each), 0)
    except (AttributeError, OSError):
        pass
    return found


# ------------------------------------------------------------------ COM, just enough to drive the Remote Desktop control
class _Guid(ctypes.Structure):
    _fields_ = [("a", ctypes.c_ulong), ("b", ctypes.c_ushort), ("c", ctypes.c_ushort), ("d", ctypes.c_ubyte * 8)]


def guid(text):
    g = _Guid()
    if ctypes.windll.ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g)) < 0:
        raise ValueError(text)
    return g


class _VarU(ctypes.Union):
    _fields_ = [("l", ctypes.c_long), ("b", ctypes.c_short), ("p", ctypes.c_void_p), ("rec", ctypes.c_void_p * 2)]


class Variant(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort), ("r3", ctypes.c_ushort),
                ("u", _VarU)]


class _DispParams(ctypes.Structure):
    _fields_ = [("args", ctypes.POINTER(Variant)), ("named", ctypes.POINTER(ctypes.c_long)),
                ("n", ctypes.c_uint), ("n_named", ctypes.c_uint)]


HR = ctypes.c_long


def vcall(ptr, index, argtypes, *args):
    table = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    hr = ctypes.WINFUNCTYPE(HR, ctypes.c_void_p, *argtypes)(table[index])(ptr, *args)
    if hr < 0:
        raise OSError("COM call %d failed 0x%08X" % (index, hr & 0xFFFFFFFF))
    return hr


def query(ptr, iid):
    out = ctypes.c_void_p()
    vcall(ptr, 0, [ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p)], ctypes.byref(guid(iid)), ctypes.byref(out))
    return out.value


def bstr(text):
    f = ctypes.windll.oleaut32.SysAllocString
    f.restype, f.argtypes = ctypes.c_void_p, [ctypes.c_wchar_p]
    return f(text)


def to_variant(v):
    x = Variant()
    if isinstance(v, bool):
        x.vt, x.u.b = 11, -1 if v else 0
    elif isinstance(v, int):
        x.vt, x.u.l = 3, v
    else:
        x.vt, x.u.p = 8, bstr(str(v))
    return x


def from_variant(x):
    if x.vt in (2, 3, 18, 19, 22, 23):
        return x.u.l
    if x.vt == 11:
        return x.u.b != 0
    if x.vt == 9:
        return Dispatch(x.u.p)
    if x.vt == 8:
        s = ctypes.wstring_at(x.u.p) if x.u.p else ""
        ctypes.windll.oleaut32.VariantClear(ctypes.byref(x))
        return s
    return None


class Dispatch:
    """Late-bound IDispatch: d.get('Connected'), d.set('Server', 'localhost'), d.call('Connect')."""

    def __init__(self, ptr):
        self.p = ptr

    def _id(self, name):
        n, out = ctypes.c_wchar_p(name), ctypes.c_long()
        vcall(self.p, 5, [ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_wchar_p), ctypes.c_uint, ctypes.c_ulong,
                          ctypes.POINTER(ctypes.c_long)], ctypes.byref(_Guid()), ctypes.byref(n), 1, 0, ctypes.byref(out))
        return out.value

    def _invoke(self, name, flags, args):
        vs = (Variant * max(1, len(args)))(*[to_variant(a) for a in reversed(args)])
        put = ctypes.c_long(-3)
        params = _DispParams(vs, ctypes.pointer(put) if flags == 4 else None, len(args), 1 if flags == 4 else 0)
        res = Variant()
        try:
            vcall(self.p, 6, [ctypes.c_long, ctypes.POINTER(_Guid), ctypes.c_ulong, ctypes.c_ushort,
                              ctypes.POINTER(_DispParams), ctypes.POINTER(Variant), ctypes.c_void_p, ctypes.c_void_p],
                  self._id(name), ctypes.byref(_Guid()), 0, flags, ctypes.byref(params), ctypes.byref(res), None, None)
        finally:
            for v in vs[:len(args)]:
                ctypes.windll.oleaut32.VariantClear(ctypes.byref(v))
        return from_variant(res)

    def get(self, name):
        return self._invoke(name, 3, [])

    def set(self, name, v):
        self._invoke(name, 4, [v])

    def call(self, name, *args):
        return self._invoke(name, 1, list(args))


def set_extended(unk, name, value):
    ext = query(unk, IID_RDP_EXT)
    v = to_variant(value)
    vcall(ext, 3, [ctypes.c_void_p, ctypes.POINTER(Variant)], bstr(name), ctypes.byref(v))


def why_closed(pid):
    """Remote Desktop's reason for this window's last disconnect, as Windows logged it (event 1026)."""
    q = "*[System[EventID=1026 and Execution[@ProcessID=%d]]]" % pid
    try:
        out = subprocess.run(["wevtutil", "qe", "Microsoft-Windows-TerminalServices-RDPClient/Operational", "/q:" + q,
                              "/c:1", "/rd:true"], capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Name='Value'>(\d+)<", out)
    return int(m.group(1)) if m else None


def fit_screen(w, h, frame, work):
    """Client size for the viewer window: the session size, scaled down (same aspect) until window + frame fit the
    screen's work area (a 2560x1440 session on a 2560x1440 monitor otherwise starts bigger than the screen)."""
    scale = min(1.0, (work[0] - frame[0]) / float(w), (work[1] - frame[1]) / float(h))
    if scale >= 1.0 or scale <= 0:
        return w, h
    cw = int(w * scale)
    return cw, round(cw * h / w)


def fit_aspect(rect, edge, frame, w, h):
    """WM_SIZING: keep the client area at w:h. rect = [l, t, r, b], frame = (extra w, extra h)."""
    l, t, r, b = rect
    if edge in (3, 6):
        cw = round((b - t - frame[1]) * w / h)
        return [l, t, l + cw + frame[0], b]
    ch = round((r - l - frame[0]) * h / w)
    return [l, b - ch - frame[1], r, b] if edge in (4, 5) else [l, t, r, t + ch + frame[1]]


# ------------------------------------------------------------------ viewer window (own process: --bg-host W H)
def host_main(w, h):
    """One window titled 'macro – Roblox' showing the whole child session. X hides it and keeps the connection."""
    u, k = ctypes.windll.user32, ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW(None, False, "Local\\BenzBgHost")
    if ctypes.get_last_error() == 183:
        return 0
    path = folder() / "host.json"
    state = {"pid": os.getpid(), "born": born(os.getpid()), "state": "starting", "at": time.time()}
    started, logged = time.time(), [""]
    log("window_open size=%dx%d" % (w, h))

    def say(**kw):
        new = kw.get("state")
        if new and new != logged[0]:
            logged[0] = new
            log("%swindow state=\"%s\" after_s=%.1f" % ("WARN " if new.startswith(("closed", "error")) else "", new,
                                                       time.time() - started))
        state.update(kw, at=time.time())
        try:
            write(path, state)
        except OSError:
            pass
    say()
    u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    ctypes.windll.ole32.OleInitialize(None)
    atl = ctypes.WinDLL("atl")
    if not atl.AtlAxWinInit():
        say(state="error: no ActiveX host on this PC")
        return 1
    k.GetModuleHandleW.restype = wintypes.HMODULE
    hinst = k.GetModuleHandleW(None)
    atl.AtlAxGetControl.argtypes = [wintypes.HWND, ctypes.POINTER(ctypes.c_void_p)]
    WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, ctypes.c_uint, wintypes.WPARAM, wintypes.LPARAM)
    u.DefWindowProcW.argtypes = [wintypes.HWND, ctypes.c_uint, wintypes.WPARAM, wintypes.LPARAM]
    u.DefWindowProcW.restype = ctypes.c_ssize_t
    box = {"ax": None, "rdp": None, "what": 0, "frame": (0, 0), "gone_at": None, "shown": False, "text": "", "end": None}
    asks = not unprotect(load_cfg().get("bg_pw") or "")
    g = ctypes.windll.gdi32
    u.BeginPaint.restype = ctypes.c_void_p
    u.BeginPaint.argtypes = u.EndPaint.argtypes = [wintypes.HWND, ctypes.c_void_p]
    u.DrawTextW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), ctypes.c_uint]
    g.SetTextColor.argtypes, g.SetBkMode.argtypes = [ctypes.c_void_p, ctypes.c_uint], [ctypes.c_void_p, ctypes.c_int]

    def quiet(session, end):
        while not quiet_startup(session) and time.time() < end:
            time.sleep(0.05)

    def tick(hwnd):
        rdp = box["rdp"]
        try:
            now = rdp.get("Connected")
        except OSError:
            now = 0
        if now == 1 and state.get("child_session") is None and child_session() is not None:
            say(child_session=child_session())
            threading.Thread(target=quiet, args=(state["child_session"], time.time() + 60), daemon=True).start()
        if now == 1 and not state.get("connected_at"):
            state["connected_at"] = time.time()
        if box["end"]:
            pass
        elif now:
            say(state="connected" if now == 1 else "password" if asks else "connecting")
        elif box["what"] and box["gone_at"] is None:
            try:
                why = rdp.get("ExtendedDisconnectReason")
            except OSError:
                why = None
            box["why"], box["gone_at"] = why, time.time()
            say(state="closing")
        box["what"] = box["what"] or now
        st = read(folder() / "status.json")
        if time.time() - _num(st.get("at")) > 5:
            st = {}
        if box.get("held") and time.time() - box["held"] > AUTORUN_HOLD_S:
            box["held"] = False
            release_autostart()
        stuck = now == 1 and not st and time.time() - state.get("connected_at", time.time()) > NO_WORKER_S
        show = stuck or bool(st.get("roblox") or st.get("open") or st.get("launching"))
        text = viewer_text(now, asks, stuck, st)
        if show != box["shown"] or text != box["text"]:
            box["shown"], box["text"] = show, text
            u.ShowWindow(box["ax"], 8 if show else 0)
            u.InvalidateRect(hwnd, None, True)
        want_ = ask(folder())
        if box["end"] or want_ is not None and not want_:        # mode off
            # First the second session signs out by itself, then the window closes. Before, the connection was cut
            # while Roblox was still drawing there (afterwards the NVIDIA Overlay was stuck in the graphics driver)
            if not box["end"]:
                box["end"] = time.time()
                say(state="closing")
                release_autostart()
                u.ShowWindow(hwnd, 0)
            if now != 1 or time.time() - box["end"] > SIGN_OUT_S:
                leave(hwnd, "window closed")
            return
        if box["gone_at"] and time.time() - box["gone_at"] > 1:
            code = why_closed(os.getpid())
            code = code if code is not None else box.get("why")
            leave(hwnd, "closed (reason %s)" % code)

    def leave(hwnd, words):
        say(state=words)
        release_autostart()
        u.ShowWindow(hwnd, 0)
        try:
            if box["rdp"].get("Connected"):
                box["rdp"].call("Disconnect")
        except OSError:
            pass
        os._exit(0)

    @WNDPROC
    def proc(hwnd, msg, wp, lp):
        if msg == 0x0005 and box["ax"]:                             # WM_SIZE: the view fills the window
            u.MoveWindow(box["ax"], 0, 0, lp & 0xFFFF, (lp >> 16) & 0xFFFF, True)
        elif msg == 0x0214:                                         # WM_SIZING: keep the game's shape
            r = ctypes.cast(lp, ctypes.POINTER(wintypes.RECT)).contents
            r.left, r.top, r.right, r.bottom = fit_aspect([r.left, r.top, r.right, r.bottom], wp, box["frame"], w, h)
            return 1
        elif msg == 0x0113:                                         # WM_TIMER
            tick(hwnd)
            return 0
        elif msg == 0x000F and not box["shown"]:                    # WM_PAINT: black with one line of text
            ps, rc = (ctypes.c_byte * 96)(), wintypes.RECT()
            dc = u.BeginPaint(hwnd, ps)
            u.GetClientRect(hwnd, ctypes.byref(rc))
            g.SetTextColor(dc, 0x00BBBBBB)
            g.SetBkMode(dc, 1)
            if box["text"].startswith("Windows asks"):
                rc.bottom //= 5
            u.DrawTextW(dc, box["text"], -1, ctypes.byref(rc), 0x25)
            u.EndPaint(hwnd, ps)
            return 0
        elif msg == 0x0010:                                         # WM_CLOSE: hide, keep the session drawing
            u.ShowWindow(hwnd, 6)                                   # SW_MINIMIZE (verify: rendering while minimised)
            return 0
        return u.DefWindowProcW(hwnd, msg, wp, lp)

    class WndClass(ctypes.Structure):
        _fields_ = [("style", ctypes.c_uint), ("proc", WNDPROC), ("cls", ctypes.c_int), ("wnd", ctypes.c_int),
                    ("inst", wintypes.HINSTANCE), ("icon", wintypes.HICON), ("cursor", wintypes.HANDLE),
                    ("bg", wintypes.HBRUSH), ("menu", wintypes.LPCWSTR), ("name", wintypes.LPCWSTR)]

    exe = roblox_exe()
    shell = ctypes.windll.shell32
    shell.ExtractIconW.restype = wintypes.HICON
    shell.ExtractIconW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, ctypes.c_uint]
    icon = shell.ExtractIconW(hinst, exe, 0) if exe else None
    u.LoadCursorW.restype = wintypes.HANDLE
    wc = WndClass(0, proc, 0, 0, hinst, icon, u.LoadCursorW(None, ctypes.c_void_p(32512)),
                  ctypes.windll.gdi32.GetStockObject(4), None, "BenzBackground")
    u.RegisterClassW(ctypes.byref(wc))
    style = 0x00CF0000
    r = wintypes.RECT(0, 0, w, h)
    u.AdjustWindowRect(ctypes.byref(r), style, False)
    box["frame"] = (r.right - r.left - w, r.bottom - r.top - h)
    u.CreateWindowExW.restype = wintypes.HWND
    u.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                  wintypes.HINSTANCE, ctypes.c_void_p]
    work = wintypes.RECT()
    cw, ch = w, h
    if u.SystemParametersInfoW(0x0030, 0, ctypes.byref(work), 0):         # SPI_GETWORKAREA
        cw, ch = fit_screen(w, h, box["frame"], (work.right - work.left, work.bottom - work.top))
    top = u.CreateWindowExW(0, "BenzBackground", "Benz Fisch – Roblox in the background", style | 0x02000000,
                            0x80000000, 0x80000000, cw + box["frame"][0], ch + box["frame"][1], None, None, hinst, None)
    ax = u.CreateWindowExW(0, "AtlAxWin", CLSID_RDP, 0x40000000 | 0x02000000, 0, 0, w, h, top, None, hinst, None)
    unk = ctypes.c_void_p()
    if not ax or atl.AtlAxGetControl(ax, ctypes.byref(unk)) < 0 or not unk.value:
        say(state="error: Remote Desktop control did not load")
        return 1
    box["ax"] = ax
    try:
        rdp = box["rdp"] = Dispatch(query(unk.value, IID_DISPATCH))
        adv = rdp.get("AdvancedSettings9")
        if child_session() is not None and not worker_status():            # left over with no macro in it
            old = child_session()
            ctypes.windll.wtsapi32.WTSLogoffSession(None, old, True)      # wait: then the logon starts the worker
            gone = time.time() + 30                                         # connecting while it still winds down
            while child_session() is not None and time.time() < gone:      # failed with reason 1 (live 22:21)
                time.sleep(0.5)
            time.sleep(2.0)
            log("leftover_signed_out session=%s why=viewer_start gone=%s" % (old, str(child_session() is None).lower()))
            say(state="starting", signed_out=old)
        set_extended(unk.value, "ConnectToChildSession", True)
        rdp.set("Server", "localhost")
        pw = unprotect(load_cfg().get("bg_pw") or "")
        name = os.environ.get("USERNAME", "")
        if pw and password_ok(name, pw) is not False:
            rdp.set("UserName", name)
            adv.set("ClearTextPassword", pw)
        rdp.set("DesktopWidth", w)
        rdp.set("DesktopHeight", h)
        adv.set("EnableCredSspSupport", True)
        adv.set("SmartSizing", True)
        for prop in ("RedirectClipboard", "RedirectDrives", "RedirectPrinters"):
            try:
                adv.set(prop, False)
            except OSError:
                pass
        try:
            rdp.get("SecuredSettings3").set("KeyboardHookMode", 0)    # Alt+Tab and the Win key stay local
            set_extended(unk.value, "AllowRelativeMouseMode", True)
        except OSError:
            pass
        release_autostart()                                                 # one left by a viewer that died
        box["held"] = hold_autostart() and time.time()
        rdp.call("Connect")
    except OSError as e:
        say(state="error: %s" % e)
        release_autostart()
        return 1
    say(state="connecting", hwnd=top)
    u.ShowWindow(top, 1)
    u.SetTimer(top, 1, 300, None)
    msg = wintypes.MSG()
    while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        u.TranslateMessage(ctypes.byref(msg))
        u.DispatchMessageW(ctypes.byref(msg))
    return 0


# ------------------------------------------------------------------ worker side (inside the child session)
def find_session(wait_s=120):
    """The background folder if this process runs in the child session the outer macro asked for, else None."""
    mine = session_of(os.getpid())
    end = time.time() + wait_s
    where = folder()
    while True:
        want_ = read(where / "want.json")
        if not want_ or not mine_folder(where) or not mine_folder(where / "want.json") or not outer_alive(want_):
            return None
        if want_.get("session") == mine:
            return None                                             # this is the outer's own session
        if read(where / "host.json").get("child_session") == mine:
            return where
        if time.time() > end:
            return None
        time.sleep(2)


# "Ghost": the replacement window Windows puts over a frozen program ("Not responding"). Roblox freezes briefly while
# loading; closing the replacement window closes Roblox (exactly when joining Fisch).
SHELL = ("Shell_TrayWnd", "Progman", "WorkerW", "Ghost")


def is_player(pid):
    """Does the process belong to Roblox? (only the file name is checked)"""
    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = ctypes.c_void_p
    h = k.OpenProcess(0x1000, False, int(pid))                      # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        n, name = wintypes.DWORD(1024), ctypes.create_unicode_buffer(1024)
        ok = k.QueryFullProcessImageNameW(ctypes.c_void_p(h), 0, name, ctypes.byref(n))
        return bool(ok) and ntpath.basename(name.value).lower().startswith("roblox")
    finally:
        k.CloseHandle(ctypes.c_void_p(h))


def game_window():
    """The game window in this session: visible, at least 300x200, titled "Roblox", from Roblox itself. If there are
    several, the front one, otherwise the one of the newest process."""
    u, found = ctypes.windll.user32, []

    def each(hwnd, _):
        buf = ctypes.create_unicode_buffer(64)
        if u.IsWindowVisible(hwnd) and u.GetWindowTextW(hwnd, buf, 64) and buf.value == "Roblox":
            r, pid = wintypes.RECT(), wintypes.DWORD()
            u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            u.GetClientRect(hwnd, ctypes.byref(r))
            if (u.IsIconic(hwnd) or (r.right >= 300 and r.bottom >= 200)) and is_player(pid.value):
                found.append((hwnd == u.GetForegroundWindow(), born(pid.value) or 0, hwnd))
        return True
    u.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(each), 0)
    return max(found)[2] if found else None


def focus(hwnd):
    """Bring Roblox to the front in the second session."""
    u, k = ctypes.windll.user32, ctypes.windll.kernel32
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, 9)
        time.sleep(0.2)
    me_, front = k.GetCurrentThreadId(), u.GetForegroundWindow()
    other = u.GetWindowThreadProcessId(front, None) if front else 0
    joined = bool(other and other != me_ and u.AttachThreadInput(me_, other, True))
    try:
        u.BringWindowToTop(hwnd)
        u.SetForegroundWindow(hwnd)
    finally:
        if joined:
            u.AttachThreadInput(me_, other, False)
    time.sleep(0.15)


def open_game(uri):
    """Open Fisch with the Roblox from roblox.com. For roblox: links Windows otherwise uses the registered program, and
    that may be the version from the Microsoft Store."""
    exe = roblox_exe() if uri.lower().startswith("roblox:") else None
    if exe:
        try:
            os.startfile(exe, "open", uri)         # Windows starts Roblox in exactly the same way
            log("roblox_start via=roblox.com store=%s" % str(roblox_store()).lower())
            return
        except OSError as e:
            log("WARN roblox_start_failed type=%s" % type(e).__name__)
    log("roblox_start via=windows store=%s" % str(roblox_store()).lower())
    os.startfile(uri)


def launch_uri(link=""):
    """Open Fisch, on the private server if wanted. None = the link is not one of roblox.com."""
    link = str(link or "").strip()
    if not link:
        return "roblox://experiences/start?placeId=" + PLACE
    m = re.fullmatch(r"https://(?:www\.)?roblox\.com/(?:[a-z]{2}(?:-[a-z]{2})?/)?games/(\d+)(?:/[^?#]*)?"
                     r"\?(?:[^#]*&)?privateServerLinkCode=([\w-]+).*", link, re.I)
    if m:
        return "roblox://experiences/start?placeId=%s&linkCode=%s" % m.groups()
    # Only the website resolves share links: it then opens Roblox
    return link if re.match(r"https://(?:www\.)?roblox\.com/share", link, re.I) else None


def tidy(hwnd, _stuck=[0]):
    """Only Roblox shows: borderless over the whole session screen; every other window minimised. Roblox's own
    windows (a game starting next to the old one) are never minimised or closed."""
    u = ctypes.windll.user32
    sw, sh = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    style = u.GetWindowLongW(hwnd, -16)
    r = wintypes.RECT()
    u.GetWindowRect(hwnd, ctypes.byref(r))
    if style & 0x00C40000 or (r.left, r.top, r.right, r.bottom) != (0, 0, sw, sh):
        u.SetWindowLongW(hwnd, -16, style & ~0x00C40000 & ~0x01000000)
        u.SetWindowPos(hwnd, 0, 0, 0, sw, sh, 0x0060)
    if u.GetForegroundWindow() == hwnd:
        return
    rpid = wintypes.DWORD()
    u.GetWindowThreadProcessId(hwnd, ctypes.byref(rpid))
    WNDENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def each(other, _):
        cls = ctypes.create_unicode_buffer(64)
        u.GetClassNameW(other, cls, 64)
        pid = wintypes.DWORD()
        u.GetWindowThreadProcessId(other, ctypes.byref(pid))
        if (other != hwnd and pid.value not in (os.getpid(), rpid.value) and u.IsWindowVisible(other)
                and not u.IsIconic(other) and u.GetWindowTextLengthW(other) and cls.value not in SHELL
                and not is_player(pid.value)):
            u.ShowWindow(other, 6)
        return True
    u.EnumWindows(WNDENUM(each), 0)
    front = u.GetForegroundWindow()
    cls = ctypes.create_unicode_buffer(64)
    u.GetClassNameW(front, cls, 64)
    pid = wintypes.DWORD()
    u.GetWindowThreadProcessId(front, ctypes.byref(pid))
    if not front or pid.value in (rpid.value, os.getpid()) or is_player(pid.value) or cls.value in SHELL:
        _stuck[0] = 0
    elif _stuck[0] == front:
        u.PostMessageW(front, 0x0010, 0, 0)                         # minimised a second ago, still in front
    else:
        _stuck[0] = front
        u.ShowWindow(front, 6)


class Worker:
    """Runs in the hidden macro inside the child session: obeys Start/Stop, reports status, keeps Roblox in front.

    `app` supplies: running() -> bool, start(), stop(why), phase() -> str, find_roblox() -> hwnd|None,
    focus(hwnd), launch_roblox() (opens the private server: True = verified in game, "open" = Roblox is open but
    the in-game Start was not clicked, "stopped" = F2 while opening, False = failed), close_roblox().
    Opening Roblox takes minutes, so it runs in its own thread: the loop keeps writing status.json meanwhile
    (a blocked loop let the status go stale and looked like BG-WORKER).
    """

    def __init__(self, app, where):
        self.app, self.where = app, Path(where)
        self.status = self.where / "status.json"
        self.seen = None
        self.showing = self.was_showing = self.open = False
        self.stopping = False
        self.launching = False
        self.need_click = False         # Roblox opened without a calibrated Start button: the user clicks Start once
        self.error = ""
        self.gone_since = None          # since when the opened Roblox is gone again
        self.reopened = 0
        self.obeyed = False             # has a command arrived here yet?
        self.spawn = lambda f: threading.Thread(target=f, daemon=True).start()
        self.logs = deque(maxlen=60)
        self.log_n = 0
        self.lock = threading.Lock()

    def add_log(self, line):
        with self.lock:
            self.log_n += 1
            self.logs.append([self.log_n, str(line)[:500]])

    def loop(self):
        while True:
            want_ = ask(self.where)
            if want_ is not None and not want_:
                self.leave()
                return
            cmd = read(self.where / "cmd.json") if want_ and mine_folder(self.where / "cmd.json") else {}
            if cmd and cmd.get("n") != self.seen:
                if self.seen is not None or _num(cmd.get("at")) >= _num(want_.get("at")):
                    self.obey(cmd.get("do"))
                self.seen = cmd.get("n")
            if want_ and self.app.running() and not self.stopping and not outer_alive(want_):
                self.stopping = True
                log("worker outer_closed action=stop")
                self.app.stop("The macro was closed in the main window")
            elif want_ and self.app.running() and not self.stopping and cut_off():
                self.stopping = True
                log("worker window_gone action=stop")
                self.app.stop("Windows disconnected the background window, fishing has stopped. F1 opens it again "
                              "(BG-DISCONNECTED)")
            elif not self.app.running():
                self.stopping = False
            self.front()
            self.report()
            time.sleep(1.0)

    def obey(self, do):
        log("worker obey=%s" % do)
        self.obeyed = True
        if do == "start" and not self.app.running() and not self.launching:
            self.error = ""
            if self.app.find_roblox() is None:
                self.launching, self.need_click = True, False
                self.reopened = 0
                self.spawn(self.launch)
                return
            self.need_click = False
            self.app.start()
        elif do == "stop":
            self.need_click = False
            self.app.stop("Stop in the main window")
        elif do == "shot":
            self.app.screenshot()

    def launch(self):
        """Open Roblox here; start the macro only once the game is verified in."""
        try:
            got = self.app.launch_roblox()
        except Exception as e:
            log("WARN launch_failed type=%s msg=\"%s\"" % (type(e).__name__, e))
            got = False
        finally:
            self.launching = False
        log("worker launch result=%s" % got)
        if got is True:
            self.app.start()
        elif got == "open":
            self.need_click = True
        elif got == "stopped":
            pass                                    # F2 while opening: nothing to report
        else:
            self.error = "BG-ROBLOXSTART"

    def front(self):
        self.showing = False
        self.open = False
        try:
            hwnd = self.app.find_roblox()
            self.open = bool(hwnd)
            if hwnd or not self.need_click or self.launching:
                self.gone_since = None
            elif self.gone_since is None:
                self.gone_since = time.time()
            elif time.time() - self.gone_since > 6:         # closed again before fishing: open it again by itself
                self.gone_since, self.need_click = None, False
                if self.reopened < 2:
                    self.reopened += 1
                    log("WARN roblox_gone action=reopen n=%d" % self.reopened)
                    self.launching = True
                    self.spawn(self.launch)
                else:
                    self.error = "BG-ROBLOXSTART"
            if hwnd:
                tidy(hwnd)
                if ctypes.windll.user32.GetForegroundWindow() != hwnd:
                    self.app.focus(hwnd)
                self.showing = ctypes.windll.user32.GetForegroundWindow() == hwnd
            if self.showing != self.was_showing:
                log("%sroblox_in_front=%s" % ("" if self.showing else "WARN ", str(self.showing).lower()))
                self.was_showing = self.showing
        except Exception as e:
            log("WARN front_failed type=%s msg=\"%s\"" % (type(e).__name__, e))

    def report(self):
        with self.lock:
            logs, n = list(self.logs), self.log_n
        try:
            write(self.status, {"at": time.time(), "pid": os.getpid(), "running": bool(self.app.running()),
                                "phase": str(self.app.phase() or "")[:200], "session": session_of(os.getpid()),
                                "roblox": self.showing, "open": self.open,
                                "launching": self.launching, "need_click": self.need_click, "error": self.error,
                                "logs": logs, "log_n": n, "seen": self.seen, "obeyed": self.obeyed})
        except OSError:
            pass

    def leave(self):
        """Mode switched off: stop, close Roblox here, sign this session out."""
        log("worker leave")
        try:
            if self.app.running():
                self.app.stop("Background mode switched off")
            self.app.close_roblox()
        except Exception:
            pass
        try:
            os.remove(self.status)
        except OSError:
            pass
        ctypes.windll.user32.ExitWindowsEx(0, 0)                    # EWX_LOGOFF: this session only
        time.sleep(3)
        os._exit(0)


# ------------------------------------------------------------------ main window: start and stop
class Outer:
    """Starts and stops the macro in the second session. Everything slow runs in its own thread."""

    def __init__(self, load):
        self.load = load                # returns the current config
        self.text = ""                  # message while the second session itself says nothing
        self.fix = None                 # "admin": a Windows setting is missing, the interface asks about it
        self.last = None                # reason of the last disconnect
        self.cancel = threading.Event()
        self.thread = None

    def busy(self):
        return bool(self.thread and self.thread.is_alive())

    def refuse(self, code, extra=""):
        m = message(code)
        self.text = "%s %s (%s)%s" % (m["what"], m["steps"][0] if m["steps"] else "", code, extra)
        self.fix = m["fix"]
        log("WARN refused code=%s" % code)

    def start(self):
        if not self.busy():
            self.cancel.clear()
            self.fix = None
            self.thread = threading.Thread(target=self._start, daemon=True)
            self.thread.start()

    def _start(self):
        try:
            cfg = self.load()
            if closing():
                self.text = "The second session is still closing, one moment …"
                end = time.time() + SIGN_OUT_S + 5
                while closing() and time.time() < end and not self.cancel.wait(0.3):
                    pass
                if self.cancel.is_set():
                    self.text = "Stopped"
                    return
            if worker_status() and host_status().get("state") == "connected":
                want(cfg)                       # everything is open: start fishing at once
                send("start")
                log("start_sent")
                self.text = ""
                return
            self.text = "Checking Windows …"
            if launch_uri(cfg.get("bg_link")) is None:
                self.text = "The private server link in config.json (bg_link) is not a roblox.com link."
                return
            f = facts()
            log(facts_line(f))
            blocking = [c for c in issues(cfg, f, conflict=bool(roblox_here())) if CATALOG[c]["block"]]
            if blocking:
                return self.refuse(blocking[0])
            self.text = "Opening the second session …"
            if not worker_status() or not host_status():
                open_viewer(cfg)
            else:
                want(cfg)
            st = wait_connected(halt=self.cancel.is_set)
            if self.cancel.is_set():
                self.text = "Stopped"
                return
            if st != "connected":
                m = re.search(r"reason (\d+)", st or "")
                self.last = int(m.group(1)) if m else None
                code = DISCONNECT_CODES.get(self.last, "BG-0")
                if self.last == 516 and f.get("rdp_off"):
                    code = "BG-RDPOFF"
                self.refuse(code)
                if code == "BG-RDPOFF":
                    self.fix = "rdp"
                return
            self.text = "The macro is starting in the second session (about 1 minute) …"
            end = time.time() + 300
            while not worker_status() and time.time() < end and not self.cancel.wait(1):
                pass
            if self.cancel.is_set():
                self.text = "Stopped"
            elif not worker_status():
                self.refuse("BG-WORKER")
            else:
                send("start")
                log("start_sent")
                self.text = ""
        except Exception as e:
            log("ERROR start_failed type=%s msg=\"%s\"" % (type(e).__name__, e))
            self.text = "Background mode could not start: %s" % e

    def stop(self):
        """Send stop. If the macro there does not answer within 3 s, it is ended."""
        self.cancel.set()
        self.text = ""
        if not worker_status():
            return
        send("stop")
        sent = read(folder() / "cmd.json").get("n")

        def watch():
            time.sleep(STOP_CONFIRM_S)
            st = worker_status()
            if st and _num(st.get("seen"), -1) < _num(sent, 0) and st.get("pid"):
                log("WARN worker_unanswered_stop ended=%s" % end_process(st["pid"]))
        threading.Thread(target=watch, daemon=True).start()
