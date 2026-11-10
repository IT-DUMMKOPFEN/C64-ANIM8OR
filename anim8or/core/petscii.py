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

CHARACTER SETS (the C64 has two in its ROM):

    "all"    upper case / graphics set, all 256 characters
    "full"   the same 256 characters, but text characters (letters, digits,
             punctuation, also reversed) are preferred: graphics characters
             must be clearly better (TEXT_FOCUS)
    "text"   lower / upper case set: letters, digits, punctuation and their
             reversed forms - no graphics characters
    "chars"  lower / upper case set: letters, digits, punctuation only, not
             reversed

COLOUR SCHEMES: "colour" (any of the 16 colours per cell), "grey" (black,
three greys, white) or "mono" (one colour, chosen by the user). The
background colour can be chosen as well.

The character shapes are those of the C64 character ROM (screen codes 0-255,
128-255 reversed).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .imageproc import C64_PALETTE

RESOURCES = Path(__file__).resolve().parent.parent / "resources"
CANDIDATES = 4
BLANK = 32                         # space: no dots (the colour does not matter)

CHARSETS = ("all", "full", "text", "chars")
SCHEMES = ("colour", "grey", "mono")
GREYS = (0, 11, 12, 15, 1)         # black, dark grey, grey, light grey, white
TEXT_FOCUS = 0.15                  # "full": graphics characters cost 15 % more
DEFAULT_FG = 5                     # green
DEFAULT_BG = 0                     # black

# text characters (screen codes): upper case set 0-63 (@ A-Z [ £ ] ^ <-,
# space, punctuation, digits); lower / upper case set 0-63 (a-z ...) and
# 65-90 (A-Z)
_TEXT_UPPER = np.arange(64)
_TEXT_LOWER = np.concatenate([np.arange(64), np.arange(65, 91)])


def lower_set(charset: str) -> bool:
    """Does the character set use the lower / upper case ROM set?"""
    return charset in ("text", "chars")


@lru_cache(maxsize=2)
def glyphs(lower: bool = False) -> np.ndarray:
    """(256, 64) float32: 1 where the character has a dot."""
    name = "petscii_glyphs_lower.bin" if lower else "petscii_glyphs.bin"
    g = np.frombuffer((RESOURCES / name).read_bytes(), np.uint8)
    return np.unpackbits(g).reshape(256, 64).astype(np.float32)


@lru_cache(maxsize=4)
def allowed(charset: str) -> np.ndarray:
    """The screen codes a character set may use (sorted)."""
    if charset in ("all", "full"):
        return np.arange(256)
    if charset == "text":
        return np.concatenate([_TEXT_LOWER, _TEXT_LOWER + 128])
    if charset == "chars":
        return _TEXT_LOWER.copy()
    raise ValueError(f"unknown character set {charset}")


@lru_cache(maxsize=4)
def penalty(charset: str) -> np.ndarray:
    """(256,) cost factor per screen code: 1, or more for graphics ("full")."""
    f = np.ones(256, np.float32)
    if charset == "full":
        text = np.zeros(256, bool)
        text[_TEXT_UPPER] = True
        text[_TEXT_UPPER + 128] = True
        f[~text] = 1.0 + TEXT_FOCUS
    return f


def fg_colours(scheme: str, fg: int = DEFAULT_FG, bg: int = DEFAULT_BG) -> np.ndarray:
    if scheme == "colour":
        c = np.arange(16)
    elif scheme == "grey":
        c = np.array(GREYS)
    elif scheme == "mono":
        return np.array([fg])
    else:
        raise ValueError(f"unknown colour scheme {scheme}")
    return c[c != bg]


@lru_cache(maxsize=2)
def _empty_codes(lower: bool = False) -> np.ndarray:
    return glyphs(lower).sum(1) == 0


def _distances(px: np.ndarray) -> np.ndarray:
    """px (..., 3) 0..255 -> (..., 16) redmean distances to the C64 colours."""
    pal = C64_PALETTE.astype(np.float32)
    r = (px[..., None, 0] + pal[:, 0]) / 2.0
    d = px[..., None, :] - pal
    return np.sqrt((512.0 + r) * d[..., 0] ** 2 / 256.0 + 4.0 * d[..., 1] ** 2
                   + (767.0 - r) * d[..., 2] ** 2 / 256.0)


def convert_frame(rgb: np.ndarray, prev: tuple | None = None,
                  stability: float = 8.0, charset: str = "all", scheme: str = "colour",
                  fg: int = DEFAULT_FG, bg: int = DEFAULT_BG) -> tuple[np.ndarray, np.ndarray]:
    """rgb (200, 320, 3) 0..255 (colour adjustments already applied).

    Returns (chars, colours), each (25, 40) uint8. prev: (chars, colours) of
    the previous frame for the stability rule. ("mono": the colours are all fg.)
    """
    lower = lower_set(charset)
    codes = allowed(charset)
    px = rgb.astype(np.float32).reshape(25, 8, 40, 8, 3).transpose(0, 2, 1, 3, 4)
    px = px.reshape(1000, 64, 3)
    D = _distances(px)                                     # (1000, 64, 16)
    dbg = D[..., bg]                                       # the background colour
    base = dbg.sum(1)                                      # all pixels background
    fgs = fg_colours(scheme, fg, bg)
    # candidate colours: the lower bound with a free choice per pixel
    lower_b = np.minimum(D[..., fgs], dbg[..., None]).sum(1)      # (1000, nfg)
    k_n = min(CANDIDATES, fgs.size)
    cand = fgs[np.argsort(lower_b, axis=1)[:, :k_n]]      # (1000, K) colour numbers
    delta = np.take_along_axis(D, cand[:, None, :], axis=2) - dbg[..., None]  # (1000,64,K)
    G = glyphs(lower)[codes]                               # (n, 64)
    pen = penalty(charset)[codes]
    dots = np.einsum("cpk,gp->ckg", delta, G, optimize=True)
    cost = base[:, None, None] + dots
    if (pen > 1).any():
        # text focus: for graphics characters the gain over an empty cell
        # counts less, so they must be clearly better than a text character
        cost = base[:, None, None] + dots / pen[None, None, :]
    flat = cost.reshape(1000, -1)
    best = flat.argmin(1)
    k = best // codes.size
    chars = codes[best % codes.size].astype(np.uint8)
    cols = cand[np.arange(1000), k].astype(np.uint8)
    best_cost = flat[np.arange(1000), best]
    blank_cost = base
    use_blank = blank_cost <= best_cost
    chars[use_blank] = BLANK
    best_cost = np.minimum(best_cost, blank_cost)
    GA = glyphs(lower)
    if prev is not None and stability > 0:
        pc = prev[0].reshape(-1).astype(np.int64)
        pk = prev[1].reshape(-1).astype(np.int64)
        dfg = D[np.arange(1000), :, pk]                    # (1000, 64)
        pcost = base + ((dfg - dbg) * GA[pc]).sum(1)
        keep = pcost <= best_cost * (1.0 + stability / 100.0) + 1e-3
        chars[keep] = pc[keep]
        cols[keep] = pk[keep]
    if scheme == "mono":
        cols[:] = fg
    else:
        empty = _empty_codes(lower)[chars]                 # colour does not show:
        if prev is not None:                               # keep the old one (less data)
            cols[empty] = prev[1].reshape(-1)[empty]
        else:
            cols[empty] = 0
    return chars.reshape(25, 40), cols.reshape(25, 40)


def render(chars: np.ndarray, cols: np.ndarray, lower: bool = False,
           bg: int = DEFAULT_BG) -> np.ndarray:
    """(25, 40) chars + colours -> (200, 320, 3) uint8 picture."""
    G = glyphs(lower).reshape(256, 8, 8)
    dots = G[chars.reshape(-1)][..., None]                 # (1000, 8, 8, 1)
    colour = C64_PALETTE[cols.reshape(-1)][:, None, None, :].astype(np.float32)
    back = C64_PALETTE[bg].astype(np.float32)
    img = (dots * colour + (1 - dots) * back).reshape(25, 40, 8, 8, 3).transpose(0, 2, 1, 3, 4)
    return img.reshape(200, 320, 3).astype(np.uint8)
