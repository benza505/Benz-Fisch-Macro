"""Builds the EXE and the finished ZIP.

    pip install -r requirements.txt pyinstaller
    python build.py            -> release/Benz_Fisch_Macro_<version>_Windows.zip

Raise the number in version.py first."""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from version import VERSION

ME = Path(__file__).resolve().parent
NAME = "Benz Fisch Macro"

# what Windows shows under Properties -> Details
INFO = """VSVersionInfo(
  ffi=FixedFileInfo(filevers=({v}, 0), prodvers=({v}, 0), mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0,
                    date=(0, 0)),
  kids=[StringFileInfo([StringTable("040904B0", [
          StringStruct("CompanyName", "Benz"), StringStruct("FileDescription", "{name}"),
          StringStruct("FileVersion", "{version}"), StringStruct("InternalName", "{name}"),
          StringStruct("LegalCopyright", "GPL-3.0, source code included"),
          StringStruct("OriginalFilename", "{name}.exe"), StringStruct("ProductName", "{name}"),
          StringStruct("ProductVersion", "{version}")])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])])])
"""

# the macro never uses video or AVIF, they only make the EXE bigger
SPEC = """a = Analysis([{script!r}], pathex=[{src!r}], datas={datas!r}, hiddenimports={hidden!r},
             excludes=["PIL._avif", "PIL.AvifImagePlugin", "yaml"])
a.binaries = [b for b in a.binaries if "videoio_ffmpeg" not in b[0]]
exe = EXE(PYZ(a.pure), a.scripts, a.binaries, a.datas, name={name!r}, icon={icon!r}, version={info!r},
          console=False, upx=False)
"""


def main():
    data = [(str(ME / f), ".") for f in ("Fish_Macro.ico", "shake.png", "digits.png", "fish.txt", "LICENSE", "ORIGIN.md")]
    data += [(str(ME / "rod_images"), "rod_images")]
    work = Path(tempfile.mkdtemp(prefix="fisch-build-"))
    try:
        info = work / "info.txt"
        info.write_text(INFO.format(name=NAME, version=VERSION, v=", ".join(VERSION.split("."))), "utf-8")
        spec = work / "macro.spec"
        spec.write_text(SPEC.format(script=str(ME / "macro.py"), src=str(ME), datas=data, hidden=["PIL._tkinter_finder"], name=NAME,
                                    icon=str(ME / "Fish_Macro.ico"), info=str(info)), "utf-8")
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "ERROR",
                        "--distpath", str(work / "dist"), "--workpath", str(work / "build"), str(spec)], check=True)
        exe = work / "dist" / (NAME + ".exe")
        out = ME / "release"
        out.mkdir(exist_ok=True)
        target = out / ("Benz_Fisch_Macro_%s_Windows.zip" % VERSION)
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:       # only these files: nothing personal can get in
            for f in (exe, ME / "LICENSE", ME / "ORIGIN.md"):
                z.write(f, f.name)
        for f in (exe, target):
            print(hashlib.sha256(f.read_bytes()).hexdigest(), f.name)
        print("%s %.1f MB" % (target, target.stat().st_size / 1024 ** 2))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
