"""A conversion project: source clip + settings -> black/white frames -> packed data."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import packer
from .imageproc import Adjustments, otsu_threshold, quarter_symbols, to_bits, to_grey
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


@dataclass
class Settings:
    fps: int = DEFAULT_FPS
    start: float = 0.0                    # seconds
    end: float = 0.0                      # seconds (0 = until the end of the clip)
    adj: Adjustments = field(default_factory=Adjustments)
    quality: str = DEFAULT_QUALITY        # "full" or "quarter"

    @property
    def quarter(self) -> bool:
        return self.quality == "quarter"

    def copy(self) -> "Settings":
        return replace(self, adj=replace(self.adj))


@dataclass
class Result:
    settings: Settings
    indices: np.ndarray          # kept-frame index for every animation frame
    bits: np.ndarray             # (n, 25, 40) or quarter: (n, 50, 80) uint8, 1 = white
    threshold: int               # threshold actually used
    data: bytes                  # packed data (format v3, quarter: v4)
    stats: packer.PackStats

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
    def fits(self) -> bool:
        return self.size <= packer.DATA_LIMIT

    @property
    def duration(self) -> float:
        return self.frames / self.settings.fps if self.settings.fps else 0.0


def effective_range(clip: SourceClip, s: Settings) -> tuple[float, float]:
    start = min(max(0.0, s.start), clip.duration)
    end = clip.duration if s.end <= 0 else min(s.end, clip.duration)
    if end < start:
        end = start
    return start, end


def frames_bits(clip: SourceClip, s: Settings) -> tuple[np.ndarray, np.ndarray, int]:
    """(indices, bits, threshold) for the settings.

    bits: (n, 25, 40) for the full-block quality, (n, 50, 80) for quarter blocks.
    """
    start, end = effective_range(clip, s)
    idx = clip.sample(s.fps, start, end)
    source = clip.fine if s.quarter else clip.cells
    if len(idx) == 0:
        return idx, np.zeros((0,) + source.shape[1:3], np.uint8), s.adj.threshold
    used = np.unique(idx)
    grey_used = to_grey(source[used], s.adj)                  # (u, 25, 40) / (u, 50, 80)
    pos = np.searchsorted(used, idx)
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


def convert(clip: SourceClip, s: Settings) -> Result:
    idx, bits, threshold = frames_bits(clip, s)
    data, stats = packer.pack((_rows(f, s.quarter) for f in bits), quarter=s.quarter)
    return Result(settings=s.copy(), indices=idx, bits=bits, threshold=threshold,
                  data=data, stats=stats)


def fit_by_shortening(clip: SourceClip, s: Settings, limit: int | None = None) -> Settings | None:
    """Same frame rate, shorter end time so that the data fits. None = nothing fits."""
    limit = packer.DATA_LIMIT if limit is None else limit
    idx, bits, _ = frames_bits(clip, s)
    n = packer.max_frames_that_fit((_rows(f, s.quarter) for f in bits), limit,
                                   quarter=s.quarter)
    if n == 0:
        return None
    start, _ = effective_range(clip, s)
    new = s.copy()
    new.end = start + n / s.fps
    return new


def fit_by_lower_fps(clip: SourceClip, s: Settings, limit: int | None = None) -> Settings | None:
    """Same range, the highest frame rate (<= current) that fits. None = even 3 fps is too much."""
    limit = packer.DATA_LIMIT if limit is None else limit
    for fps in range(s.fps, FPS_MIN - 1, -1):
        trial = s.copy()
        trial.fps = fps
        idx, bits, _ = frames_bits(clip, trial)
        p = packer.Packer(quarter=s.quarter)
        fits = True
        for f in bits:
            p.add_frame(_rows(f, s.quarter))
            if p.size_if_finished() > limit:
                fits = False
                break
        if fits:
            return trial
    return None
