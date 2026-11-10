"""Image processing: from a source picture to 40 x 25 black/white cells.

Pipeline for every frame:
    1. geometry      centre-crop to 4:3 and scale to 40 x 25 cells, and to
                     80 x 50 points for the quarter-block quality (see fit_to_c64)
    2. colour        red/green/blue gain, saturation, brightness, contrast, gamma
    3. grey          luminance  0.299 R + 0.587 G + 0.114 B
    4. invert        optional
    5. threshold     grey >= threshold -> white (1), else black (0);
                     the threshold is set by hand or found automatically (Otsu)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image

from .packer import SCR_H, SCR_W

# Size of the small source picture kept for the preview (4:3).
PREVIEW_W, PREVIEW_H = 192, 144
# Intermediate size used for the 4:3 crop before the reduction to cells.
WORK_W, WORK_H = 320, 240
# Quarter-block quality: every cell is split into 2 x 2 points.
FINE_W, FINE_H = 2 * SCR_W, 2 * SCR_H

LUMA = np.array([0.299, 0.587, 0.114])
LUMA_INT = np.array([299.0, 587.0, 114.0])   # exact integer weights, / 1000


# ---------------------------------------------------------------------------
# 1. geometry
# ---------------------------------------------------------------------------

def geometry_mode(w: int, h: int) -> str:
    """How a source of w x h pixels is mapped onto the 40 x 25 C64 screen.

    'native'  up to 40 x 25 pixels: one pixel = one cell, centred (pixel art
              made for the C64 screen stays exactly as it is)
    'scaled'  an exact multiple of 40 x 25 (80 x 50, 320 x 200 ...): already
              C64-shaped, scaled down without cropping
    'crop'    everything else: the centre 4:3 part is cut out and scaled
    """
    if w <= SCR_W and h <= SCR_H:
        return "native"
    if w % SCR_W == 0 and h % SCR_H == 0 and w // SCR_W == h // SCR_H:
        return "scaled"
    return "crop"


def crop_box_4_3(w: int, h: int) -> tuple[int, int, int, int]:
    """The centred 4:3 rectangle (left, top, right, bottom) of a w x h picture."""
    if w * 3 > h * 4:                  # wider than 4:3 -> cut left and right
        cw = round(h * 4 / 3)
        left = (w - cw) // 2
        return left, 0, left + cw, h
    ch = round(w * 3 / 4)              # taller than 4:3 -> cut top and bottom
    top = (h - ch) // 2
    return 0, top, w, top + ch


def fit_to_c64(img: Image.Image) -> tuple[np.ndarray, np.ndarray, Image.Image]:
    """Return (cells, fine, preview).

    cells    uint8 array (25, 40, 3): the mean colour of every C64 cell
    fine     uint8 array (50, 80, 3): the mean colour of every quarter of a cell
    preview  RGB picture PREVIEW_W x PREVIEW_H (4:3) of the same area
    """
    img = img.convert("RGB")
    w, h = img.size
    mode = geometry_mode(w, h)
    if mode == "native":
        canvas = Image.new("RGB", (SCR_W, SCR_H), (0, 0, 0))
        canvas.paste(img, ((SCR_W - w) // 2, (SCR_H - h) // 2))
        cells = np.asarray(canvas, dtype=np.uint8).copy()
        fine = cells.repeat(2, axis=0).repeat(2, axis=1)       # one cell = 2 x 2 equal points
        preview = canvas.resize((PREVIEW_W, PREVIEW_H), Image.NEAREST)
        return cells, fine, preview
    if mode == "scaled":
        work = img
    else:
        work = img.crop(crop_box_4_3(w, h)).resize((WORK_W, WORK_H), Image.BOX)
    cells = np.asarray(work.resize((SCR_W, SCR_H), Image.BOX), dtype=np.uint8).copy()
    fine = np.asarray(work.resize((FINE_W, FINE_H), Image.BOX), dtype=np.uint8).copy()
    preview = work.resize((PREVIEW_W, PREVIEW_H), Image.BOX)
    return cells, fine, preview


def quarter_symbols(points: np.ndarray) -> np.ndarray:
    """(..., 50, 80) points 0/1 -> (..., 25, 40) quarter-block symbols 0..15.

    bit 0 = upper left, bit 1 = upper right, bit 2 = lower left, bit 3 = lower right
    """
    p = points.astype(np.uint8)
    return (p[..., 0::2, 0::2] | p[..., 0::2, 1::2] << 1
            | p[..., 1::2, 0::2] << 2 | p[..., 1::2, 1::2] << 3)


def quarter_points(symbols: np.ndarray) -> np.ndarray:
    """The reverse of quarter_symbols: (..., 25, 40) symbols -> (..., 50, 80) points."""
    s = np.asarray(symbols, dtype=np.uint8)
    out = np.zeros(s.shape[:-2] + (2 * s.shape[-2], 2 * s.shape[-1]), np.uint8)
    out[..., 0::2, 0::2] = s & 1
    out[..., 0::2, 1::2] = (s >> 1) & 1
    out[..., 1::2, 0::2] = (s >> 2) & 1
    out[..., 1::2, 1::2] = (s >> 3) & 1
    return out


# ---------------------------------------------------------------------------
# 2.-5. colour, grey, invert, threshold
# ---------------------------------------------------------------------------

@dataclass
class Adjustments:
    brightness: int = 0        # -100 .. 100
    contrast: int = 0          # -100 .. 100
    gamma: float = 1.0         # 0.2 .. 3.0   (>1 = brighter mid tones)
    saturation: int = 100      # 0 .. 200 %
    red: int = 100             # 0 .. 200 %  gain of the red channel
    green: int = 100           # 0 .. 200 %
    blue: int = 100            # 0 .. 200 %
    invert: bool = False
    threshold: int = 128       # 1 .. 255 (used when auto_threshold is off)
    auto_threshold: bool = True

    def is_neutral_colour(self) -> bool:
        return (self.brightness == 0 and self.contrast == 0 and self.gamma == 1.0
                and self.saturation == 100 and self.red == 100
                and self.green == 100 and self.blue == 100)

    def to_dict(self) -> dict:
        return asdict(self)


def apply_colour(rgb: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Apply the colour adjustments. rgb: (..., 3) values 0..255. Returns float64 0..255."""
    x = rgb.astype(np.float64)
    if adj.is_neutral_colour():
        return x
    gains = np.array([adj.red, adj.green, adj.blue], dtype=np.float64) / 100.0
    x = x * gains
    if adj.saturation != 100:
        grey = (x @ LUMA)[..., None]
        x = grey + (x - grey) * (adj.saturation / 100.0)
    if adj.brightness:
        x = x + adj.brightness * 2.55
    if adj.contrast:
        factor = ((adj.contrast + 100) / 100.0) ** 2        # 0 .. 4
        x = (x - 127.5) * factor + 127.5
    x = np.clip(x, 0.0, 255.0)
    if adj.gamma != 1.0:
        x = 255.0 * (x / 255.0) ** (1.0 / adj.gamma)
    return x


def to_grey(rgb: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Adjusted luminance 0..255 (float64), inverted if requested."""
    g = (apply_colour(rgb, adj) @ LUMA_INT) / 1000.0
    if adj.invert:
        g = 255.0 - g
    return g


def otsu_threshold(grey: np.ndarray) -> int:
    """Otsu's method: the threshold that best separates dark from bright values."""
    values = np.clip(np.floor(grey.ravel() + 1e-9), 0, 255).astype(np.int64)
    if values.size == 0:
        return 128
    hist = np.bincount(values, minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)                    # pixels with value <= t
    m0 = np.cumsum(hist * levels)
    w1 = total - w0
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 / total - m0) ** 2 / (w0 * w1 / total)
    between[(w0 == 0) | (w1 == 0)] = -1.0
    t = int(np.argmax(between))             # values <= t are black
    if between[t] < 0:                      # only one value in the picture
        return 128
    return t + 1                            # threshold: grey >= t+1 -> white


def to_bits(grey: np.ndarray, threshold: int) -> np.ndarray:
    """1 = white, 0 = black."""
    return (grey >= threshold).astype(np.uint8)


def preview_adjusted(preview: Image.Image, adj: Adjustments) -> Image.Image:
    """The colour preview with the colour adjustments (and invert) applied."""
    arr = np.asarray(preview.convert("RGB"))
    if adj.is_neutral_colour() and not adj.invert:
        return preview
    x = apply_colour(arr, adj)
    if adj.invert:
        x = 255.0 - x
    return Image.fromarray(np.round(x).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# grey levels and the 16 C64 colours (only with the cruncher)
# ---------------------------------------------------------------------------

# The C64 palette ("Colodore" by pepto, close to a real PAL C64).
C64_PALETTE = np.array([
    (0x00, 0x00, 0x00),   # 0  black
    (0xFF, 0xFF, 0xFF),   # 1  white
    (0x81, 0x33, 0x38),   # 2  red
    (0x75, 0xCE, 0xC8),   # 3  cyan
    (0x8E, 0x3C, 0x97),   # 4  purple
    (0x56, 0xAC, 0x4D),   # 5  green
    (0x2E, 0x2C, 0x9B),   # 6  blue
    (0xED, 0xF1, 0x71),   # 7  yellow
    (0x8E, 0x50, 0x29),   # 8  orange
    (0x55, 0x38, 0x00),   # 9  brown
    (0xC4, 0x6C, 0x71),   # 10 light red
    (0x4A, 0x4A, 0x4A),   # 11 dark grey
    (0x7B, 0x7B, 0x7B),   # 12 grey
    (0xA9, 0xFF, 0x9F),   # 13 light green
    (0x70, 0x6D, 0xEB),   # 14 light blue
    (0xB2, 0xB2, 0xB2),   # 15 light grey
], dtype=np.float64)

# Grey mode: symbol 0..4 -> C64 colour, and the brightness of each level.
GREY_COLOURS = (0, 11, 12, 15, 1)
GREY_LEVELS = np.array([0.0, 74.0, 123.0, 178.0, 255.0])


def auto_levels(grey: np.ndarray) -> np.ndarray:
    """Stretch the brightness so that 1 % of the values are black and 1 % white."""
    lo, hi = np.percentile(grey, [1.0, 99.0]) if grey.size else (0.0, 255.0)
    if hi - lo < 1.0:
        return grey
    return np.clip((grey - lo) * (255.0 / (hi - lo)), 0.0, 255.0)


def to_grey_symbols(grey: np.ndarray) -> np.ndarray:
    """Brightness 0..255 -> grey symbol 0..4 (nearest of the five C64 grey levels)."""
    mids = (GREY_LEVELS[1:] + GREY_LEVELS[:-1]) / 2.0
    return np.searchsorted(mids, grey, side="right").astype(np.uint8)


def to_colour_symbols(rgb: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Adjusted RGB -> the nearest of the 16 C64 colours (symbol = colour number).

    The distance weighs the channels like the eye does ("redmean" formula).
    """
    x = apply_colour(rgb, adj)
    if adj.invert:
        x = 255.0 - x
    flat = x.reshape(-1, 3)
    pal = C64_PALETTE
    rmean = (flat[:, None, 0] + pal[None, :, 0]) / 2.0
    d = flat[:, None, :] - pal[None, :, :]
    dist = ((512.0 + rmean) * d[..., 0] ** 2 / 256.0 + 4.0 * d[..., 1] ** 2
            + (767.0 - rmean) * d[..., 2] ** 2 / 256.0)
    return dist.argmin(axis=1).astype(np.uint8).reshape(rgb.shape[:-1])


def symbols_to_rgb(symbols: np.ndarray, colours: str, look: dict | None = None) -> np.ndarray:
    """Grey or colour symbols (25, 40) -> RGB picture (25, 40, 3) uint8 for the preview;
    PETSCII (2, 25, 40) -> (200, 320, 3) (look: character set and background)."""
    if colours == "petscii":
        from .petscii import render
        look = look or {}
        return render(symbols[0], symbols[1], bool(look.get("lower")), look.get("bg", 0))
    if colours == "grey":
        idx = np.array(GREY_COLOURS, np.uint8)[symbols]
    else:
        idx = symbols
    return C64_PALETTE[idx].astype(np.uint8)
