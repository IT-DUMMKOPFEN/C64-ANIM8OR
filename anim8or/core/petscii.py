"""16-colour PETSCII: every cell gets one of the 256 C64 characters and a colour.

For every 8 x 8 cell of the 320 x 200 picture the converter looks for the
character and the foreground colour that reproduce the cell best on a black
background:

    cost(char, colour) = sum over the 64 pixels of the distance between the
                         pixel and (colour where the character has a dot,
                         black where it has none)

The distance weighs red, green and blue like the eye does ("redmean"). For
speed only the 4 most promising colours of a cell are tried against all 256
characters (one matrix product). STABILITY: if the character and colour of
the previous frame are almost as good (within `stability` percent), they
are kept - that avoids flicker and saves a lot of data.

The character shapes are those of the C64 character ROM, upper case /
graphics set (screen codes 0-255, 128-255 reversed).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .imageproc import C64_PALETTE

RESOURCES = Path(__file__).resolve().parent.parent / "resources"
CANDIDATES = 4
BLANK = 32                         # space: no dots (the colour does not matter)


@lru_cache(maxsize=1)
def glyphs() -> np.ndarray:
    """(256, 64) float32: 1 where the character has a dot."""
    g = np.frombuffer((RESOURCES / "petscii_glyphs.bin").read_bytes(), np.uint8)
    return np.unpackbits(g).reshape(256, 64).astype(np.float32)


@lru_cache(maxsize=1)
def _empty_codes() -> np.ndarray:
    return glyphs().sum(1) == 0


def _distances(px: np.ndarray) -> np.ndarray:
    """px (..., 3) 0..255 -> (..., 16) redmean distances to the C64 colours."""
    pal = C64_PALETTE.astype(np.float32)
    r = (px[..., None, 0] + pal[:, 0]) / 2.0
    d = px[..., None, :] - pal
    return np.sqrt((512.0 + r) * d[..., 0] ** 2 / 256.0 + 4.0 * d[..., 1] ** 2
                   + (767.0 - r) * d[..., 2] ** 2 / 256.0)


def convert_frame(rgb: np.ndarray, prev: tuple | None = None,
                  stability: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """rgb (200, 320, 3) 0..255 (colour adjustments already applied).

    Returns (chars, colours), each (25, 40) uint8. prev: (chars, colours) of
    the previous frame for the stability rule.
    """
    px = rgb.astype(np.float32).reshape(25, 8, 40, 8, 3).transpose(0, 2, 1, 3, 4)
    px = px.reshape(1000, 64, 3)
    D = _distances(px)                                     # (1000, 64, 16)
    dbg = D[..., 0]                                        # background: black
    base = dbg.sum(1)                                      # all pixels background
    # candidate colours: the lower bound with a free choice per pixel
    lower = np.minimum(D, dbg[..., None]).sum(1)          # (1000, 16)
    lower[:, 0] = np.inf                                   # black foreground = blank
    cand = np.argsort(lower, axis=1)[:, :CANDIDATES]      # (1000, K)
    delta = np.take_along_axis(D, cand[:, None, :], axis=2) - dbg[..., None]  # (1000,64,K)
    G = glyphs()                                           # (256, 64)
    cost = base[:, None, None] + np.einsum("cpk,gp->ckg", delta, G, optimize=True)
    flat = cost.reshape(1000, -1)
    best = flat.argmin(1)
    k = best // 256
    chars = (best % 256).astype(np.uint8)
    cols = cand[np.arange(1000), k].astype(np.uint8)
    best_cost = flat[np.arange(1000), best]
    blank_cost = base
    use_blank = blank_cost <= best_cost
    chars[use_blank] = BLANK
    best_cost = np.minimum(best_cost, blank_cost)
    if prev is not None and stability > 0:
        pc = prev[0].reshape(-1).astype(np.int64)
        pk = prev[1].reshape(-1).astype(np.int64)
        dfg = D[np.arange(1000), :, pk]                    # (1000, 64)
        pcost = base + ((dfg - dbg) * G[pc]).sum(1)
        keep = pcost <= best_cost * (1.0 + stability / 100.0) + 1e-3
        chars[keep] = pc[keep]
        cols[keep] = pk[keep]
    empty = _empty_codes()[chars]                          # colour does not show:
    if prev is not None:                                   # keep the old one (less data)
        cols[empty] = prev[1].reshape(-1)[empty]
    else:
        cols[empty] = 0
    return chars.reshape(25, 40), cols.reshape(25, 40)


def render(chars: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """(25, 40) chars + colours -> (200, 320, 3) uint8 picture (black background)."""
    G = glyphs().reshape(256, 8, 8)
    dots = G[chars.reshape(-1)]                            # (1000, 8, 8)
    colour = C64_PALETTE[cols.reshape(-1)][:, None, None, :]
    img = (dots[..., None] * colour).reshape(25, 40, 8, 8, 3).transpose(0, 2, 1, 3, 4)
    return img.reshape(200, 320, 3).astype(np.uint8)
