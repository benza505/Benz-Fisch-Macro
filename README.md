# Benz Fisch Macro

A free, open source fishing macro for the Roblox game **Fisch** on Windows. It casts, clicks SHAKE, reels the fish in and
casts again.

It **only looks at the screen and uses the mouse and keyboard**, like a person would. It does not read or change the memory of
Roblox, does not inject anything and does not modify any game files.

## Download

Get the ZIP from the [Releases](../../releases/latest) page, extract **the whole ZIP** and start `Benz Fisch Macro.exe` in the folder
`Benz Fisch Macro`. The EXE needs the folder `_internal` next to it, so do not move it out alone. Python is not needed.

## How to use

1. Open Roblox, join Fisch and stand at the water. The rod belongs on key **1**.
2. Press **F1**. The macro takes the rod and starts fishing.

| Key | What it does |
|---|---|
| F1 | Start / stop |
| F8 | Exit |

## Features

- Works at any resolution, windowed or full screen, also on slow PCs with 15 to 30 FPS
- Finds the reel bar by its shape, so changed colours, glowing effects and slashes are no problem
- 20 rods with a special reel bar or minigame can be selected, others are detected automatically
- Plays the minigames of the Blackfairy Rod, Pinion's Aria, Oppressor and others
- Tries to dodge the attacks of bosses while reeling (Helios Sunray, The Olympian Devil). Only tested with a recording so far:
  catching bosses with the macro is **not guaranteed**
- Random cast power, or speed mode for good PCs
- **Scan view**: shows in the game what the macro sees
- **Discord messages** (optional): rare catches, lost fish, problems and an hourly summary through your own webhook
- **Background mode** (optional): Roblox runs in a second Windows session in its own window while you use the PC normally

Some rods and minigames have only been tested with recordings so far. Feedback is welcome.

## Requirements

- Windows 10 or 11 (64 bit). The scan view needs Windows 10 version 2004 or newer.
- Background mode needs Windows **Pro or Enterprise**.

## Privacy and safety

- There is **no automatic updater**, no telemetry and no account. If a newer version is on GitHub, the window shows a hint, and a
  click opens this page in your browser. Nothing is downloaded or installed by itself.
- The macro **keeps no logs and saves no pictures**. It looks at the game picture only to find the reel bar and the buttons, and
  forgets it right away.
- There are only two connections to the internet: to GitHub, to ask for the number of the newest version (at the start and every
  six hours, nothing about you is sent), and to Discord, only if you enter your own webhook link. Links and passwords are stored
  encrypted by Windows. Some of the Discord messages contain a picture of the game.
- Settings and learned rods are in `%LOCALAPPDATA%\Benz Fisch Macro English` ("Files" at the bottom right opens the folder). They
  stay on your PC.
- Background mode changes a few Windows settings (it allows a second session and may start or turn on Remote Desktop) and needs
  your Windows password for signing in there. It asks before doing so, and **Reset** puts the settings back. If you do not use
  background mode, nothing in Windows is changed.

### My antivirus shows a warning

The EXE is not signed (a certificate costs money) and is built with PyInstaller, which ships Python along with the program. Some virus
scanners flag such programs in general. You do not have to trust the EXE: all of the source code is here, and you can run or
build it yourself. Every release lists the SHA-256 of the files, so you can check that your download is unchanged.

- **"Not commonly downloaded" or "Windows protected your PC"** is not a virus detection. Windows and browsers show it for new
  programs without a paid signature that only few people have downloaded yet.
- **A named threat** (for example something ending in `!ml`) is a guess by the scanner. Please open an issue with the name of the
  scanner and the threat, so that it can be reported to the maker as a false alarm.

## Run or build it yourself

With Python 3.11 on Windows:

```
pip install -r requirements.txt
python macro.py
```

Build the program folder and the ZIP:

```
pip install pyinstaller
python build.py
```

| File | Content |
|---|---|
| `macro.py` | main window and the fishing itself |
| `vision.py` | image recognition: reel bar, SHAKE button, cast meter, slots |
| `control.py` | when to hold and when to release while reeling |
| `profiles.py`, `bands.py`, `games.py` | special rods and minigames |
| `bosses.py` | attacks of bosses and how to dodge them |
| `background.py` | background mode |
| `discord.py`, `ocr.py` | Discord messages, text recognition |
| `ui.py`, `scan.py` | interface, scan view |
| `rods.py`, `paths.py` | learned rods, folders |

## License and credits

GPL-3.0, see [LICENSE](LICENSE). Background mode is partly based on MMacro 1.4.2 by Manas, details in [ORIGIN.md](ORIGIN.md).

This project is not affiliated with Roblox Corporation or the makers of Fisch. Check the current rules of the game before you
use it. You use it at your own risk.
