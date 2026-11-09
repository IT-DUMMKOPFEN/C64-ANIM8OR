"""A conversion project: source clip + settings -> black/white frames -> packed data."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import cruncher, packer
from .imageproc import (Adjustments, auto_levels, otsu_threshold, quarter_symbols, to_bits,
                        to_colour_symbols, to_grey, to_grey_symbols)
from .video import SourceClip

FPS_MIN = 3
FPS_MAX = 25
DEFAULT_FPS = 6

# Quality: "full" = one black or white block per cell (40 x 25, format v3),
#          "quarter" = 2 x 2 quarter blocks per cell (80 x 50, format v4).
QUALITIES = ("full", "quarter")
DEFAULT_QUALITY = "full"
# From this frame rate on the app shows a warning (the C64 may be too slow).
FPS_WARN = {"full": 12, "quarter": 10}

# The same for the ACX cruncher (its decruncher has more to do per cell in the
# 4-bit modes; measured with fast-moving videos on the emulated C64).
FPS_WARN_ACX = {"full": 16, "quarter": 13, "grey": 13, "colour": 13}


def fps_warn(packer_name: str, mode_key: str) -> int:
    """From this frame rate on the app warns. mode_key: full, quarter, grey, colour."""
    if packer_name == "acx":
        return FPS_WARN_ACX[mode_key]
    return FPS_WARN[mode_key]


# Packer: "nibble" = the ANIM8OR nibble packer (formats v3 / v4),
#         "acx"    = the ANIM8OR cruncher (much smaller, needed for grey and colour).
PACKERS = ("nibble", "acx")
DEFAULT_PACKER = "nibble"
# Colours: "bw" = black and white, "grey" = black, 3 greys, white,
#          "colour" = the 16 C64 colours. Grey and colour need the cruncher and
#          full blocks (one colour per character cell).
COLOUR_MODES = ("bw", "grey", "colour")
DEFAULT_COLOURS = "bw"



@dataclass
class Settings:
    fps: int = DEFAULT_FPS
    start: float = 0.0                    # seconds
    end: float = 0.0                      # seconds (0 = until the end of the clip)
    adj: Adjustments = field(default_factory=Adjustments)
    quality: str = DEFAULT_QUALITY        # "full" or "quarter"
    packer: str = DEFAULT_PACKER          # "nibble" or "acx"
    colours: str = DEFAULT_COLOURS        # "bw", "grey" or "colour"

    def __post_init__(self):
        if self.packer not in PACKERS or self.colours not in COLOUR_MODES \
                or self.quality not in QUALITIES:
            raise ValueError("bad settings")
        if self.colours != "bw" and (self.packer != "acx" or self.quality != "full"):
            raise ValueError("grey and colour need the cruncher and full blocks")

    @property
    def quarter(self) -> bool:
        return self.quality == "quarter"

    @property
    def crunch_mode(self) -> str:
        """The cruncher mode: bw, quarter, grey or colour."""
        if self.colours != "bw":
            return self.colours
        return "quarter" if self.quarter else "bw"

    @property
    def bitmap(self) -> bool:
        """True when the player shows the picture in bitmap mode (grey, colour)."""
        return self.colours != "bw"

    def copy(self) -> "Settings":
        return replace(self, adj=replace(self.adj))


@dataclass
class Result:
    settings: Settings
    indices: np.ndarray          # kept-frame index for every animation frame
    bits: np.ndarray             # (n, 25, 40) or quarter: (n, 50, 80) uint8, 1 = white;
                                 # grey / colour: (n, 25, 40) symbols (grey 0..4, colour 0..15)
    threshold: int               # threshold actually used (black/white only)
    data: bytes                  # packed data (nibble format v3 / v4, or ACX)
    stats: object                # packer.PackStats or cruncher.CrunchStats

    @property
    def quarter(self) -> bool:
        return self.settings.quarter

    @property
    def frames(self) -> int:
        return len(self.indices)

    @property
    def size(self) -> int:
        return len(self.data)

    @property
    def limit(self) -> int:
        return data_limit(self.settings)

    @property
    def fits(self) -> bool:
        return self.size <= self.limit

    @property
    def cells(self) -> np.ndarray:
        """(n, 25, 40) symbols as the packer stores them."""
        return cells_of(self.bits, self.quarter)

    @property
    def duration(self) -> float:
        return self.frames / self.settings.fps if self.settings.fps else 0.0


def data_limit(s: Settings) -> int:
    """Bytes available for the data in a single .prg."""
    from . import prg
    if s.packer == "nibble":
        return packer.DATA_LIMIT
    return prg.data_limit(prg.player_key(crunch_mode=s.crunch_mode))


def effective_range(clip: SourceClip, s: Settings) -> tuple[float, float]:
    start = min(max(0.0, s.start), clip.duration)
    end = clip.duration if s.end <= 0 else min(s.end, clip.duration)
    if end < start:
        end = start
    return start, end


def frames_bits(clip: SourceClip, s: Settings) -> tuple[np.ndarray, np.ndarray, int]:
    """(indices, bits, threshold) for the settings.

    bits: (n, 25, 40) for the full-block quality, (n, 50, 80) for quarter blocks;
    grey and colour: (n, 25, 40) symbols, the threshold is then 0.
    """
    start, end = effective_range(clip, s)
    idx = clip.sample(s.fps, start, end)
    source = clip.fine if s.quarter else clip.cells
    if len(idx) == 0:
        return idx, np.zeros((0,) + source.shape[1:3], np.uint8), s.adj.threshold
    used = np.unique(idx)
    pos = np.searchsorted(used, idx)
    if s.colours == "colour":
        return idx, to_colour_symbols(source[used], s.adj)[pos], 0
    if s.colours == "grey":
        grey = to_grey(source[used], s.adj)
        if s.adj.auto_threshold:
            grey = auto_levels(grey[pos])
            return idx, to_grey_symbols(grey), 0
        return idx, to_grey_symbols(grey)[pos], 0
    grey_used = to_grey(source[used], s.adj)                  # (u, 25, 40) / (u, 50, 80)
    if s.adj.auto_threshold:
        threshold = otsu_threshold(grey_used[pos])
    else:
        threshold = int(s.adj.threshold)
    bits = to_bits(grey_used, threshold)[pos]
    return idx, bits, threshold


def cells_of(bits: np.ndarray, quarter: bool) -> np.ndarray:
    """The values the packer stores: the bits themselves, or quarter-block symbols."""
    return quarter_symbols(bits) if quarter else bits


def _rows(bits_frame: np.ndarray, quarter: bool = False) -> list[bytes]:
    cells = cells_of(bits_frame, quarter)
    return [cells[r].tobytes() for r in range(packer.SCR_H)]


def pack_frames(s: Settings, bits: np.ndarray):
    """(data, stats) with the packer of the settings."""
    if s.packer == "acx":
        return cruncher.crunch(cells_of(bits, s.quarter), mode=s.crunch_mode)
    return packer.pack((_rows(f, s.quarter) for f in bits), quarter=s.quarter)


def new_packer(s: Settings):
    """A packer object with add_frame() / size_if_finished() for the settings."""
    if s.packer == "acx":
        return cruncher.Cruncher(mode=s.crunch_mode)
    return packer.Packer(quarter=s.quarter)


def _frame_for(p, s: Settings, f: np.ndarray):
    return cells_of(f, s.quarter) if s.packer == "acx" else _rows(f, s.quarter)


def convert(clip: SourceClip, s: Settings) -> Result:
    idx, bits, threshold = frames_bits(clip, s)
    data, stats = pack_frames(s, bits)
    return Result(settings=s.copy(), indices=idx, bits=bits, threshold=threshold,
                  data=data, stats=stats)


def fit_by_shortening(clip: SourceClip, s: Settings, limit: int | None = None) -> Settings | None:
    """Same frame rate, shorter end time so that the data fits. None = nothing fits."""
    limit = data_limit(s) if limit is None else limit
    idx, bits, _ = frames_bits(clip, s)
    p = new_packer(s)
    n = 0
    for f in bits:
        p.add_frame(_frame_for(p, s, f))
        if p.size_if_finished() > limit:
            break
        n += 1
    if n == 0:
        return None
    start, _ = effective_range(clip, s)
    new = s.copy()
    new.end = start + n / s.fps
    return new


def fit_by_lower_fps(clip: SourceClip, s: Settings, limit: int | None = None) -> Settings | None:
    """Same range, the highest frame rate (<= current) that fits. None = even 3 fps is too much."""
    limit = data_limit(s) if limit is None else limit
    for fps in range(s.fps, FPS_MIN - 1, -1):
        trial = s.copy()
        trial.fps = fps
        idx, bits, _ = frames_bits(clip, trial)
        p = new_packer(s)
        fits = True
        for f in bits:
            p.add_frame(_frame_for(p, s, f))
            if p.size_if_finished() > limit:
                fits = False
                break
        if fits:
            return trial
    return None
