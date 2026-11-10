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

"shade" (2 colours with shading): one character colour on one background,
like the C64 start screen. The picture is first turned into brightness
(dark = background, bright = character colour), and a character is chosen
not only for its dots but for how bright it looks: the cost compares the
dots, and the averages of 2 x 2, 4 x 4 and 8 x 8 dots (weighted more). So
grey areas get dense or sparse characters (checkerboards, letters, signs),
edges get matching shapes - the typical look of PETSCII art.

The character shapes are those of the C64 character ROM (screen codes 0-255,
128-255 reversed). The ROM has two sets (ROMS): "upper" = upper case and
graphics (the set after power-on), "lower" = lower and upper case (fewer
graphics). Every character choice works with either set; "" = automatic
(text choices: lower / upper case, the others: upper case and graphics).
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
ROMS = ("upper", "lower")
SCHEMES = ("colour", "grey", "mono", "shade")
# "shade": the weights of the dots and of the averages over 2x2, 4x4 and 8x8
# dots (per value, the averages are 0..1 like the dots)
SHADE_WEIGHTS = (2.0, 3.0, 4.0, 10.0)
GREYS = (0, 11, 12, 15, 1)         # black, dark grey, grey, light grey, white
TEXT_FOCUS = 0.15                  # "full": graphics characters cost 15 % more
DEFAULT_FG = 5                     # green
DEFAULT_BG = 0                     # black

# text characters (screen codes): upper case set 0-63 (@ A-Z [ £ ] ^ <-,
# space, punctuation, digits); lower / upper case set 0-63 (a-z ...) and
# 65-90 (A-Z)
_TEXT_UPPER = np.arange(64)
_TEXT_LOWER = np.concatenate([np.arange(64), np.arange(65, 91)])


def lower_set(charset: str, rom: str = "") -> bool:
    """Does it use the lower / upper case ROM set? rom: "upper", "lower" or ""
    (automatic: the text choices use lower / upper case)."""
    if rom:
        return rom == "lower"
    return charset in ("text", "chars")


def _text_codes(lower: bool) -> np.ndarray:
    return _TEXT_LOWER if lower else _TEXT_UPPER


@lru_cache(maxsize=2)
def glyphs(lower: bool = False) -> np.ndarray:
    """(256, 64) float32: 1 where the character has a dot."""
    name = "petscii_glyphs_lower.bin" if lower else "petscii_glyphs.bin"
    g = np.frombuffer((RESOURCES / name).read_bytes(), np.uint8)
    return np.unpackbits(g).reshape(256, 64).astype(np.float32)


@lru_cache(maxsize=16)
def allowed(charset: str, lower: bool | None = None) -> np.ndarray:
    """The screen codes a character choice may use (sorted). lower: the ROM set
    (None: the automatic one of the choice)."""
    if lower is None:
        lower = lower_set(charset)
    text = _text_codes(lower)
    if charset in ("all", "full"):
        return np.arange(256)
    if charset == "text":
        return np.concatenate([text, text + 128])
    if charset == "chars":
        return text.copy()
    raise ValueError(f"unknown character set {charset}")


@lru_cache(maxsize=16)
def penalty(charset: str, lower: bool | None = None) -> np.ndarray:
    """(256,) cost factor per screen code: 1, or more for graphics ("full")."""
    if lower is None:
        lower = lower_set(charset)
    f = np.ones(256, np.float32)
    if charset == "full":
        text = np.zeros(256, bool)
        t = _text_codes(lower)
        text[t] = True
        text[t + 128] = True
        f[~text] = 1.0 + TEXT_FOCUS
    return f


def fg_colours(scheme: str, fg: int = DEFAULT_FG, bg: int = DEFAULT_BG) -> np.ndarray:
    if scheme == "colour":
        c = np.arange(16)
    elif scheme == "grey":
        c = np.array(GREYS)
    elif scheme in ("mono", "shade"):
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


def _features(x: np.ndarray) -> np.ndarray:
    """(n, 64) 0..1 -> (n, 64 + 16 + 4 + 1) weighted: the dots and the averages
    of 2 x 2, 4 x 4 and 8 x 8 dots (for "shade")."""
    n = x.shape[0]
    b = x.reshape(n, 8, 8)
    m2 = b.reshape(n, 4, 2, 4, 2).mean((2, 4)).reshape(n, 16)
    m4 = b.reshape(n, 2, 4, 2, 4).mean((2, 4)).reshape(n, 4)
    m8 = x.mean(1, keepdims=True)
    w = [np.sqrt(v) for v in SHADE_WEIGHTS]
    return np.concatenate([x * w[0], m2 * w[1] * 2, m4 * w[2] * 4, m8 * w[3] * 8], axis=1)


@lru_cache(maxsize=8)
def _glyph_features(lower: bool, charset: str) -> tuple[np.ndarray, np.ndarray]:
    codes = allowed(charset, lower)
    f = _features(glyphs(lower)[codes]).astype(np.float32)
    return f, (f * f).sum(1)


def brightness(rgb: np.ndarray, fg: int, bg: int) -> np.ndarray:
    """(200, 320, 3) 0..255 -> (1000, 64) 0..1: 1 = the character colour (the
    brighter of the two colours gets the bright parts of the picture)."""
    y = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114) / 255.0
    pal = C64_PALETTE.astype(np.float32)
    lum = pal @ np.array([0.299, 0.587, 0.114], np.float32)
    # the whole range of the two colours: the darkest 3 % become background,
    # the brightest 3 % character colour
    lo, hi = np.percentile(y, (3.0, 97.0))
    if hi - lo > 0.05:
        y = np.clip((y - lo) / (hi - lo), 0.0, 1.0)
    if lum[fg] < lum[bg]:
        y = 1.0 - y                                     # dark characters on light
    return y.reshape(25, 8, 40, 8).transpose(0, 2, 1, 3).reshape(1000, 64).astype(np.float32)


def _convert_shade(rgb: np.ndarray, prev: tuple | None, stability: float, charset: str,
                   fg: int, bg: int, rom: str = "") -> tuple[np.ndarray, np.ndarray]:
    lower = lower_set(charset, rom)
    codes = allowed(charset, lower)
    gf, gsq = _glyph_features(lower, charset)
    tf = _features(brightness(rgb, fg, bg))
    tsq = (tf * tf).sum(1)
    cost = tsq[:, None] + gsq[None, :] - 2.0 * (tf @ gf.T)    # (1000, n) >= 0
    if charset == "full":
        cost = cost * penalty(charset, lower)[codes][None, :]
    best = cost.argmin(1)
    best_cost = cost[np.arange(1000), best]
    chars = codes[best].astype(np.uint8)
    if prev is not None and stability > 0:
        pos = np.full(256, -1)
        pos[codes] = np.arange(codes.size)
        pc = pos[prev[0].reshape(-1).astype(np.int64)]
        ok = pc >= 0
        pcost = np.where(ok, cost[np.arange(1000), np.maximum(pc, 0)], np.inf)
        # relative to the error of the cell (and a little of its brightness)
        keep = pcost - best_cost <= (best_cost + 0.1 * tsq + 1.0) * stability / 100.0
        chars[keep] = prev[0].reshape(-1)[keep]
    cols = np.full(1000, fg, np.uint8)
    return chars.reshape(25, 40), cols.reshape(25, 40)


def convert_frame(rgb: np.ndarray, prev: tuple | None = None,
                  stability: float = 8.0, charset: str = "all", scheme: str = "colour",
                  fg: int = DEFAULT_FG, bg: int = DEFAULT_BG,
                  rom: str = "") -> tuple[np.ndarray, np.ndarray]:
    """rgb (200, 320, 3) 0..255 (colour adjustments already applied).

    Returns (chars, colours), each (25, 40) uint8. prev: (chars, colours) of
    the previous frame for the stability rule. ("mono": the colours are all fg.)
    """
    if scheme == "shade":
        return _convert_shade(rgb, prev, stability, charset, fg, bg, rom)
    lower = lower_set(charset, rom)
    codes = allowed(charset, lower)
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
    pen = penalty(charset, lower)[codes]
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
