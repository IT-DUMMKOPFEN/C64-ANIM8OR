"""Shared helpers for the tests."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def acme_path() -> str | None:
    return os.environ.get("ACME") or shutil.which("acme")


def have_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def make_gif(path: Path, frames: list, durations, size=(40, 25)) -> Path:
    """frames: list of (25, 40) or (h, w) arrays of 0/1 -> black/white GIF."""
    pal = [0, 0, 0, 255, 255, 255] + [0] * (254 * 3)
    imgs = []
    for f in frames:
        im = Image.fromarray(np.asarray(f, dtype=np.uint8), "P")
        im.putpalette(pal)
        imgs.append(im)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations,
                 loop=0, optimize=False, disposal=1)
    return path


def rect_frames() -> list:
    """The 4-frame example from the help page: a 10x5 block that moves one cell."""
    def fr(x):
        a = np.zeros((25, 40), np.uint8)
        a[10:15, x:x + 10] = 1
        return a
    return [fr(15), fr(16), fr(16), fr(16)]


def random_frames(n: int, seed: int = 1) -> list:
    rng = np.random.default_rng(seed)
    frames = []
    base = (rng.random((25, 40)) > 0.5).astype(np.uint8)
    for k in range(n):
        f = base.copy()
        kind = k % 5
        if kind == 0:
            f = (rng.random((25, 40)) > 0.5).astype(np.uint8)          # noise
        elif kind == 1:
            f = np.roll(base, k, axis=0)                               # moved rows -> COPY
        elif kind == 2:
            f[5:20] = f[5]                                             # repeated rows -> REPEAT
        elif kind == 3:
            f[:, :] = 0
            f[:, ::2] = 1                                              # 40 runs per row
        base = f
        frames.append(f)
    return frames
