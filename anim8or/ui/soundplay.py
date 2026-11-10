"""Plays a WAV file for the sound preview, without extra packages:
Windows: winsound (part of Python), macOS: afplay, Linux: paplay, pw-play,
aplay or ffplay - whichever is there."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

_proc: subprocess.Popen | None = None
_file: str | None = None

LINUX_PLAYERS = (["paplay"], ["pw-play"], ["aplay", "-q"],
                 ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"])


def available() -> bool:
    if sys.platform.startswith("win"):
        return True
    if sys.platform == "darwin":
        return shutil.which("afplay") is not None
    return any(shutil.which(p[0]) for p in LINUX_PLAYERS)


def play(wav: bytes) -> bool:
    """Starts playing (stops what is playing). False if no player is found."""
    global _proc, _file
    stop()
    fd, path = tempfile.mkstemp(prefix="anim8or_", suffix=".wav")
    with os.fdopen(fd, "wb") as f:
        f.write(wav)
    _file = path
    if sys.platform.startswith("win"):
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        return True
    cmds = [["afplay"]] if sys.platform == "darwin" else list(LINUX_PLAYERS)
    for cmd in cmds:
        if shutil.which(cmd[0]):
            try:
                _proc = subprocess.Popen(cmd + [path], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
                return True
            except OSError:
                continue
    return False


def stop() -> None:
    global _proc, _file
    if sys.platform.startswith("win"):
        try:
            import winsound
            winsound.PlaySound(None, 0)
        except Exception:  # noqa: BLE001
            pass
    if _proc is not None:
        try:
            _proc.terminate()
        except Exception:  # noqa: BLE001
            pass
        _proc = None
    if _file is not None:
        try:
            os.remove(_file)
        except OSError:
            pass                                    # (Windows: still open - left in temp)
        _file = None
