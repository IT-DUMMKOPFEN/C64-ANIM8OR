"""A conversion project: source clip + settings -> black/white frames -> packed data."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import audio, cruncher, easyflash, packer, turbo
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
FPS_WARN_ACX = {"full": 16, "quarter": 13, "grey": 13, "colour": 13, "petscii": 10}
# TURBO copies only the cells that change: fast enough for every frame rate.
FPS_WARN_TURBO = {"full": 26, "quarter": 26, "grey": 26, "colour": 26}


def fps_warn(packer_name: str, mode_key: str, sound: str = "off") -> int:
    """From this frame rate on the app warns. mode_key: full, quarter, grey, colour."""
    if sound in FPS_WARN_SOUND:
        return FPS_WARN_SOUND[sound]["full" if mode_key == "full" else "other"]
    if packer_name in ("turbo", "delta", "huff"):
        return FPS_WARN_TURBO.get(mode_key, 26)
    if packer_name == "acx":
        return FPS_WARN_ACX[mode_key]
    return FPS_WARN[mode_key]


# Packer: "nibble" = the ANIM8OR nibble packer (formats v3 / v4),
#         "acx"    = the ANIM8OR cruncher (much smaller, needed for grey and colour),
#         "turbo"  = the fast byte format for high frame rates (bigger data),
#         "delta"  = TURBO against the last frame, with runs: about 30 % smaller,
#         "huff"   = DELTA + Huffman: nearly as small as ACX, but faster.
PACKERS = ("nibble", "acx", "turbo", "delta", "huff")
FORMAT_OF = {"acx": 0, "nibble": 1, "turbo": 2, "delta": 3, "huff": 4}
DEFAULT_PACKER = "nibble"
# Colours: "bw" = black and white, "grey" = black, 3 greys, white,
#          "colour" = the 16 C64 colours. Grey and colour need the cruncher and
#          full blocks (one colour per character cell).
COLOUR_MODES = ("bw", "grey", "colour", "petscii")
DEFAULT_COLOURS = "bw"



# Output: "prg" = a single program, "easyflash" = an EasyFlash cartridge (.crt,
# about 1 MB, ACX cruncher only). Sound only on the cartridge.
# "d64" = a 1541 disk: the player streams the data from the disk with a fast
# loader (black/white full or quarter blocks, ACX, TURBO or DELTA, no sound).
TARGETS = ("prg", "easyflash", "d64")
DISK_PACKERS = ("acx", "turbo", "delta")
DEFAULT_TARGET = "prg"
SOUNDS = ("off",) + tuple(audio.RATES)
DEFAULT_SOUND = "off"
# With sound the C64 has less time for the picture: the frame rate from which
# the app warns, per sample rate (measured on the emulated 6502 with fast videos).
FPS_WARN_SOUND = {"4k": {"full": 13, "other": 13}, "6k": {"full": 13, "other": 11},
                  "8k": {"full": 13, "other": 9}}


STEADY = (1, 2, 3, 4)          # flicker filter: frames a new cell value must last


def steady_cells(frames: np.ndarray, n: int, paired: bool = False) -> np.ndarray:
    """Flicker filter. A cell takes a new value only if that value stays for
    n frames in a row; short flickers (threshold noise, dithering) are dropped.
    frames: (k, ...) symbols. paired: PETSCII (k, 2, 25, 40) - character and
    colour of a cell count as one value."""
    if n <= 1 or len(frames) < 2:
        return frames
    f = frames.astype(np.int32)
    if paired:
        f = f[:, 0] * 16 + f[:, 1]
    k = len(f)
    ok = np.ones(f.shape, bool)
    for j in range(1, n):                       # the value holds for n frames
        same = np.zeros(f.shape, bool)
        same[:k - j] = f[j:] == f[:k - j]
        same[k - j:] = True                     # (the film ends: keep it)
        ok &= same
    out = np.empty_like(f)
    cur = f[0].copy()
    out[0] = cur
    for i in range(1, k):
        ch = (f[i] != cur) & ok[i]
        cur[ch] = f[i][ch]
        out[i] = cur
    if paired:
        res = np.empty_like(frames)
        res[:, 0] = out // 16
        res[:, 1] = out % 16
        return res
    return out.astype(frames.dtype)


@dataclass
class Settings:
    fps: int = DEFAULT_FPS
    start: float = 0.0                    # seconds
    end: float = 0.0                      # seconds (0 = until the end of the clip)
    adj: Adjustments = field(default_factory=Adjustments)
    stability: float = 8.0                # PETSCII: keep the last character if it is
                                          # nearly as good (percent)
    steady: int = 1                       # flicker filter: a cell takes a new value only
                                          # if it lasts this many frames (1 = off)
    quality: str = DEFAULT_QUALITY        # "full" or "quarter"
    packer: str = DEFAULT_PACKER          # "nibble" or "acx"
    colours: str = DEFAULT_COLOURS        # "bw", "grey" or "colour"
    target: str = DEFAULT_TARGET          # "prg", "easyflash" or "d64"
    sound: str = DEFAULT_SOUND            # "off", "4k", "6k", "8k" (EasyFlash only)
    fx: audio.SoundFx = field(default_factory=audio.SoundFx)   # how the sound is prepared
    petscii_set: str = "all"              # PETSCII: "all", "full", "text", "chars"
    petscii_rom: str = ""                 # PETSCII: ROM set "upper", "lower", "" = auto
    petscii_scheme: str = "colour"        # PETSCII: "colour", "grey", "mono", "shade"
    fg: int = 5                           # PETSCII in one colour: the characters (green)
    bg: int = 0                           # PETSCII: the background (black)
    border: int = -1                      # PETSCII: the border colour, -1 = like the
                                          # characters (one colour) / the background

    def __post_init__(self):
        if self.packer not in PACKERS or self.colours not in COLOUR_MODES \
                or self.quality not in QUALITIES or self.target not in TARGETS \
                or self.sound not in SOUNDS:
            raise ValueError("bad settings")
        if self.colours != "bw" and (self.packer == "nibble" or self.quality != "full"):
            raise ValueError("grey and colour need the cruncher and full blocks")
        if self.sound != "off" and self.target != "easyflash":
            raise ValueError("sound only on the EasyFlash cartridge")
        if self.target == "d64" and (self.colours != "bw" or self.packer not in DISK_PACKERS):
            raise ValueError("the disk: black/white with ACX, TURBO or DELTA")
        if self.steady not in STEADY:
            raise ValueError("bad flicker filter")
        from . import petscii
        if self.petscii_set not in petscii.CHARSETS or self.petscii_scheme not in petscii.SCHEMES \
                or self.petscii_rom not in ("",) + petscii.ROMS \
                or not 0 <= self.fg <= 15 or not 0 <= self.bg <= 15 \
                or not -1 <= self.border <= 15:
            raise ValueError("bad PETSCII settings")

    @property
    def period(self) -> int | None:
        """Timer period of the sound in cycles, or None."""
        return audio.RATES.get(self.sound)

    @property
    def quarter(self) -> bool:
        return self.quality == "quarter"

    @property
    def crunch_mode(self) -> str:
        """The cruncher mode: bw, quarter, grey or colour."""
        if self.colours == "petscii" and self.petscii_scheme in ("mono", "shade"):
            return "petscii_mono"
        if self.colours != "bw":
            return self.colours
        return "quarter" if self.quarter else "bw"

    @property
    def format(self) -> int:
        """The data format of the player: 0 ACX, 1 nibble, 2 TURBO, 3 DELTA, 4 HUFF."""
        return FORMAT_OF[self.packer]

    @property
    def look(self) -> dict | None:
        """PETSCII: character set and colours for the player."""
        if self.colours != "petscii":
            return None
        from . import petscii
        return {"lower": petscii.lower_set(self.petscii_set, self.petscii_rom),
                "bg": self.bg, "fg": self.fg,
                "border": self.border_colour}

    @property
    def border_colour(self) -> int:
        """PETSCII: the colour of the border (0..15)."""
        if self.border >= 0:
            return self.border
        return self.fg if self.petscii_scheme in ("mono", "shade") else self.bg

    @property
    def bitmap(self) -> bool:
        """True when the player shows the picture in bitmap mode (grey, colour)."""
        return self.colours in ("grey", "colour")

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
    sound: bytes | None = None   # EasyFlash: the packed 4-bit samples
    sound_note: str = ""         # why there is no sound (e.g. the file has none)
    fps_asked: int = 0           # > 0: the frame rate was lowered from this (sound sync)

    @property
    def sound_bytes(self) -> int:
        return len(self.sound) if self.sound else 0

    @property
    def quarter(self) -> bool:
        return self.settings.quarter

    @property
    def frames(self) -> int:
        return len(self.indices)

    @property
    def size(self) -> int:
        """Bytes in the C64 memory / on the cartridge (picture + sound)."""
        if self.settings.target == "easyflash" and self.sound:
            return easyflash.total_size(len(self.data), len(self.sound))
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
        return cells_of(self.bits, self.quarter, self.settings.crunch_mode == "petscii_mono")

    @property
    def duration(self) -> float:
        return self.frames / self.settings.fps if self.settings.fps else 0.0


def data_limit(s: Settings) -> int:
    """Bytes available for the data (single .prg or EasyFlash cartridge)."""
    from . import prg
    if s.target == "easyflash":
        return easyflash.DATA_LIMIT
    if s.target == "d64":
        from . import disk
        return disk.capacity(s.crunch_mode, s.format)
    if s.packer == "nibble":
        return packer.DATA_LIMIT
    return prg.data_limit(prg.player_key(crunch_mode=s.crunch_mode, turbo=s.format))


def effective_range(clip: SourceClip, s: Settings) -> tuple[float, float]:
    start = min(max(0.0, s.start), clip.duration)
    end = clip.duration if s.end <= 0 else min(s.end, clip.duration)
    if end < start:
        end = start
    return start, end


def _part(progress, a: float, b: float):
    """progress for a part of the work: 0..1 of the part -> a..b of the whole."""
    if progress is None:
        return None
    return lambda f: progress(a + (b - a) * min(1.0, max(0.0, f)))


def _counted(frames, n: int, progress):
    """The frames, with progress reports while a packer takes them."""
    if progress is None or n == 0:
        yield from frames
        return
    step = max(1, n // 100)
    for i, f in enumerate(frames):
        if i % step == 0:
            progress(i / n)
        yield f
    progress(1.0)


def frames_bits(clip: SourceClip, s: Settings, progress=None) -> tuple[np.ndarray, np.ndarray, int]:
    idx, bits, threshold = _frames_bits(clip, s, progress)
    if s.steady > 1 and len(bits) > 1:
        bits = steady_cells(bits, s.steady, paired=s.colours == "petscii")
    return idx, bits, threshold


def _frames_bits(clip: SourceClip, s: Settings,
                 progress=None) -> tuple[np.ndarray, np.ndarray, int]:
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
    if s.colours == "petscii":
        return idx, petscii_frames(clip, s, used, progress)[pos], 0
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


_petscii_cache: dict = {}


def petscii_frames(clip: SourceClip, s: Settings, used: np.ndarray,
                   progress=None) -> np.ndarray:
    """(len(used), 2, 25, 40): characters and colours of the kept frames `used`
    (sorted). The file is read again at 320 x 200 (slow - the result is kept)."""
    from . import petscii, video
    from .imageproc import apply_colour
    key = (clip.path, tuple(int(i) for i in used), tuple(sorted(s.adj.to_dict().items())),
           s.stability, s.petscii_set, s.petscii_scheme, s.fg, s.bg, s.petscii_rom)
    if key in _petscii_cache:
        return _petscii_cache[key]
    out = np.zeros((len(used), 2, 25, 40), np.uint8)
    pos = {int(u): k for k, u in enumerate(used)}
    prev = None
    step = max(1, len(used) // 100)
    for k, (i, img) in enumerate(video.full_frames(clip, used)):
        if progress is not None and k % step == 0:
            progress(k / len(used))
        x = apply_colour(img, s.adj)
        if s.adj.invert:
            x = 255.0 - x
        ch, co = petscii.convert_frame(x, prev, s.stability, s.petscii_set,
                                       s.petscii_scheme, s.fg, s.bg, s.petscii_rom)
        prev = (ch, co)
        out[pos[i], 0] = ch
        out[pos[i], 1] = co
    if len(_petscii_cache) > 3:
        _petscii_cache.clear()
    _petscii_cache[key] = out
    return out


def frame_preview(clip: SourceClip, s: Settings, src: int) -> tuple[np.ndarray, int]:
    """One frame with the settings - quick, for the preview while the image
    settings change: (symbols like one frame of Result.bits, threshold).
    Unlike the whole film: the automatic threshold / levels come from this
    frame only, and the flicker filter and the PETSCII stability (which
    depend on the frames before) are left out."""
    used = np.array([int(src)])
    source = clip.fine if s.quarter else clip.cells
    if s.colours == "petscii":
        from . import petscii, video
        from .imageproc import apply_colour
        for _, img in video.full_frames(clip, used):
            x = apply_colour(img, s.adj)
            if s.adj.invert:
                x = 255.0 - x
            ch, co = petscii.convert_frame(x, None, 0, s.petscii_set, s.petscii_scheme,
                                           s.fg, s.bg, s.petscii_rom)
            return np.stack([ch, co]).astype(np.uint8), 0
        raise ValueError(f"frame {src} could not be read")
    if s.colours == "colour":
        return to_colour_symbols(source[used], s.adj)[0], 0
    if s.colours == "grey":
        grey = to_grey(source[used], s.adj)
        if s.adj.auto_threshold:
            grey = auto_levels(grey)
        return to_grey_symbols(grey)[0], 0
    grey = to_grey(source[used], s.adj)
    threshold = otsu_threshold(grey) if s.adj.auto_threshold else int(s.adj.threshold)
    return to_bits(grey, threshold)[0], threshold


def cells_of(bits: np.ndarray, quarter: bool, mono: bool = False) -> np.ndarray:
    """The values the packer stores: the bits themselves, quarter-block symbols, or
    for PETSCII (n, 2, 25, 40) the 2000 cells (characters, then colours); PETSCII
    in one colour (mono): only the 1000 characters."""
    if bits.ndim == 4:
        if mono:
            return bits[:, 0].reshape(len(bits), -1)
        return bits.reshape(len(bits), -1)
    if bits.ndim == 3 and bits.shape[0] == 2 and mono:      # one PETSCII frame
        return bits[0].reshape(-1)
    return quarter_symbols(bits) if quarter else bits


def _rows(bits_frame: np.ndarray, quarter: bool = False) -> list[bytes]:
    cells = cells_of(bits_frame, quarter)
    return [cells[r].tobytes() for r in range(packer.SCR_H)]


def pack_frames(s: Settings, bits: np.ndarray, progress=None):
    """(data, stats) with the packer of the settings."""
    n = len(bits)
    if s.packer == "acx":
        return cruncher.crunch(_counted(cells_of(bits, s.quarter, _mono(s)), n, progress),
                               mode=s.crunch_mode)
    if s.packer in ("turbo", "delta"):
        return turbo.crunch(_counted(cells_of(bits, s.quarter, _mono(s)), n, progress),
                            mode=s.crunch_mode, bank=_bank(s), delta=s.packer == "delta")
    if s.packer == "huff":
        from . import huff
        return huff.crunch(_counted(cells_of(bits, s.quarter, _mono(s)), n, progress),
                           mode=s.crunch_mode, bank=_bank(s))
    return packer.pack(_counted((_rows(f, s.quarter) for f in bits), n, progress),
                       quarter=s.quarter)


def new_packer(s: Settings):
    """A packer object with add_frame() / size_if_finished() for the settings."""
    if s.packer == "acx":
        return cruncher.Cruncher(mode=s.crunch_mode)
    if s.packer in ("turbo", "delta"):
        return turbo.Turbo(mode=s.crunch_mode, bank=_bank(s), delta=s.packer == "delta")
    if s.packer == "huff":
        from . import huff
        return huff.Huff(mode=s.crunch_mode, bank=_bank(s))
    return packer.Packer(quarter=s.quarter)


def _bank(s: Settings) -> int | None:
    """TURBO on the EasyFlash: the cells of a span never cross a bank."""
    return easyflash.BANK_SIZE if s.target == "easyflash" else None


def _frame_for(p, s: Settings, f: np.ndarray):
    if s.packer != "nibble":
        return cells_of(f, s.quarter, _mono(s))
    return _rows(f, s.quarter)


def _mono(s: Settings) -> bool:
    return s.crunch_mode == "petscii_mono"


_sound_cache: dict = {}


def sound_for(clip: SourceClip, s: Settings, ticks: int) -> bytes | None:
    """The packed 4-bit samples for the animation, or None (no sound wanted / none in the file)."""
    if s.sound == "off" or not getattr(clip, "has_audio", False) or ticks == 0:
        return None
    return audio.pack(sound_levels(clip, s, ticks))


def source_sound(clip: SourceClip, s: Settings, ticks: int) -> np.ndarray:
    """The sound of the range as it is in the file, one value per C64 sample
    (cached: changing the sound settings does not read the file again)."""
    start, _ = effective_range(clip, s)
    n = audio.samples_for_ticks(ticks, s.fps, s.period)
    key = (clip.path, round(start, 4), n, s.period)
    if key not in _sound_cache:
        if len(_sound_cache) > 4:
            _sound_cache.clear()
        _sound_cache[key] = audio.load(clip.path, start,
                                       n * s.period / audio.SOURCE_CYCLES_PER_S, s.period)[:n]
    return _sound_cache[key]


def sound_levels(clip: SourceClip, s: Settings, ticks: int) -> np.ndarray:
    """The 4-bit levels the C64 plays."""
    return audio.to_4bit(audio.process(source_sound(clip, s, ticks), s.period, s.fx))


def sound_preview(clip: SourceClip, s: Settings, ticks: int, sid: str = "8580",
                  original: bool = False) -> bytes:
    """A WAV file: how the sound will sound on the C64 (or the original)."""
    if original:
        x = source_sound(clip, s, ticks)
        rate = audio.CPU_HZ / s.period
        t = np.arange(int(x.size / rate * 44100)) * (rate / 44100)
        y = np.interp(t, np.arange(x.size), x)
        peak = max(np.abs(y).max(), 1e-6)
        return audio.wav_bytes(y / peak * 0.9)
    return audio.wav_bytes(audio.preview(sound_levels(clip, s, ticks), s.period, sid))


def _petscii_cached(clip: SourceClip, s: Settings) -> bool:
    return any(k[0] == clip.path and k[3:] == (s.stability, s.petscii_set, s.petscii_scheme,
                                                s.fg, s.bg, s.petscii_rom)
               for k in _petscii_cache)


def convert(clip: SourceClip, s: Settings, progress=None) -> Result:
    """progress: called with 0..1 now and then (from the worker thread)."""
    slow = s.colours == "petscii" and not _petscii_cached(clip, s)
    a = 0.75 if slow else 0.1                            # reading the frames
    idx, bits, threshold = frames_bits(clip, s, _part(progress, 0.0, a))
    note = ""
    snd = None
    if s.target == "easyflash" and s.sound != "off":
        if getattr(clip, "has_audio", False):
            try:
                snd = sound_for(clip, s, len(bits))
            except audio.AudioError as e:
                note = str(e)
        else:
            note = "The file has no sound."
    data, stats = pack_frames(s, bits, _part(progress, a + 0.05, 1.0))
    return Result(settings=s.copy(), indices=idx, bits=bits, threshold=threshold,
                  data=data, stats=stats, sound=snd, sound_note=note)


def speed_report(r: Result):
    """The speed check of the C64 for a result (speed.SpeedReport)."""
    from . import disk, speed
    s = r.settings
    if s.target == "d64":
        return disk.speed_check(r.stats.frame_info, s.crunch_mode, s.format, s.fps)
    mode = s.crunch_mode
    if s.packer in ("turbo", "delta", "huff"):
        mode = s.packer + "_" + mode
    return speed.check(r.stats.frame_info, mode, s.fps, s.period if r.sound else None)


def in_sync(r: Result) -> bool:
    """With sound: the picture is never more than 0.2 s behind the sound."""
    rep = speed_report(r)
    return rep.max_late <= 0.2 and rep.end_late < 0.1


def convert_in_sync(clip: SourceClip, s: Settings, progress=None) -> Result:
    """convert(); with sound the frame rate is lowered for the whole film until
    the C64 keeps up - so the picture never falls behind the sound.
    result.fps_asked = the frame rate of the settings (when it was lowered)."""
    r = convert(clip, s, _part(progress, 0.0, 0.85 if s.sound != "off" else 1.0))
    if not r.sound or not getattr(r.stats, "frame_info", None):
        return r
    asked = s.fps
    tried = 0
    while not in_sync(r) and r.settings.fps > 1 and tried < 6:
        rep = speed_report(r)
        fps = r.settings.fps
        if rep.load >= 0.99:                          # far too slow
            guess = int(fps / (rep.end_late / max(r.duration, 0.1) + 1.0) / 1.15)
        else:                                         # too slow in places
            guess = int(fps * 0.75)
        fps = max(1, min(fps - 1, guess))
        tried += 1
        r = convert(clip, replace(s, fps=fps), _part(progress, 0.85 + 0.025 * (tried - 1),
                                                     0.85 + 0.025 * tried))
    if progress:
        progress(1.0)
    if r.settings.fps != asked:
        r.fps_asked = asked
    return r


def _sound_bytes_per_frame(clip: SourceClip, s: Settings) -> float:
    """Sound bytes per animation frame (EasyFlash with sound)."""
    if s.target != "easyflash" or s.sound == "off" or not getattr(clip, "has_audio", False):
        return 0.0
    return audio.tick_cycles(s.fps) / s.period / 2


def fit_by_shortening(clip: SourceClip, s: Settings, limit: int | None = None) -> Settings | None:
    """Same frame rate, shorter end time so that the data fits. None = nothing fits."""
    limit = data_limit(s) if limit is None else limit
    idx, bits, _ = frames_bits(clip, s)
    p = new_packer(s)
    extra = _sound_bytes_per_frame(clip, s)
    n = 0
    for f in bits:
        p.add_frame(_frame_for(p, s, f))
        if p.size_if_finished() + extra * (n + 1) + (easyflash.BANK_SIZE if extra else 0) > limit:
            break
        n += 1
    while n > 0:                     # check the real size (sound streams) and step back
        trial = s.copy()
        start, _ = effective_range(clip, s)
        trial.end = start + n / s.fps
        if extra == 0 or convert(clip, trial).size <= limit:
            break
        n = max(0, int(n * 0.98))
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
        extra = _sound_bytes_per_frame(clip, trial)
        fits = True
        for k, f in enumerate(bits):
            p.add_frame(_frame_for(p, s, f))
            if p.size_if_finished() + extra * (k + 1) + (easyflash.BANK_SIZE if extra else 0) > limit:
                fits = False
                break
        if fits and (extra == 0 or convert(clip, trial).size <= limit):
            return trial
    return None
