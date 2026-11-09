"""Sound for the EasyFlash cartridge: import, C64 timing and 4-bit samples.

The C64 plays the sound through the SID's master volume ($d418, 16 levels):
all three voices output a constant level and the volume scales it. Measured
with reSID-fp, this gives a clean, almost linear 4-bit output on the 6581 and
on the 8580 (the "8-bit" $d418 tricks with the filter bits switched between
levels in this model are worse than plain 4 bit, so they are not used).

The samples are made from the source sound at full quality, reduced to 4 bit
with noise shaping (the rounding error is fed back, which moves the noise to
high frequencies where it is heard less), and stored two per byte.

TIMING. The player shows a new tick every 50/fps raster frames of 19656
cycles; on the C64 (985248 cycles per second) the film therefore runs a tiny
bit faster than in the source (0.25 %). The sound is taken at the same speed:
sample j is played at cycle j * period and stands for the source time
start + j * period / 982800 s. Picture and sound use the same clock and stay
in step for any length.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

CPU_HZ = 985248                     # PAL C64
RASTER_CYCLES = 19656               # one PAL video frame
VSYNC_HZ = 50
SOURCE_CYCLES_PER_S = RASTER_CYCLES * VSYNC_HZ      # 982800: C64 cycles per film second

# Sample rates offered: name -> timer period in cycles
RATES = {"4k": 246, "6k": 164, "8k": 123}
RATE_TEXT = {"4k": "4 kHz", "6k": "6 kHz", "8k": "8 kHz"}
SILENCE = 8                         # the middle level


class AudioError(Exception):
    pass


def tick_cycles(fps: int) -> float:
    """C64 cycles of one animation tick (on average)."""
    return RASTER_CYCLES * VSYNC_HZ / fps


def sample_rate(period: int) -> float:
    """Samples per second on the C64."""
    return CPU_HZ / period


def has_audio(path: str) -> bool:
    try:
        import av
        with av.open(path) as c:
            return bool(c.streams.audio)
    except Exception:  # noqa: BLE001
        return False


def load(path: str, start: float, seconds: float, period: int) -> np.ndarray:
    """The source sound from `start` for `seconds` (film time), mono, as floats
    -1..1, one value per C64 sample of the given timer period."""
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise AudioError("Sound needs PyAV (pip install av).") from e
    rate = SOURCE_CYCLES_PER_S / period              # source samples per film second
    want = int(math.ceil(seconds * rate))
    try:
        container = av.open(path)
    except Exception as e:  # noqa: BLE001
        raise AudioError(f"Cannot open the sound: {e}") from e
    with container:
        if not container.streams.audio:
            raise AudioError("The file has no sound.")
        stream = container.streams.audio[0]
        v0 = 0.0                                     # the video timeline starts here
        if container.streams.video:
            vs = container.streams.video[0]
            if vs.start_time is not None and vs.time_base:
                v0 = float(vs.start_time * vs.time_base)
        # swr needs an integer rate: resample to it, then stretch exactly
        ir = int(round(rate))
        res = av.AudioResampler(format="flt", layout="mono", rate=ir)
        chunks = []
        t0 = None
        got = 0
        need = int(math.ceil((start + seconds) * ir)) + ir
        try:
            for frame in container.decode(stream):
                if t0 is None:
                    t0 = frame.time or 0.0
                for f in res.resample(frame):
                    a = f.to_ndarray().reshape(-1)
                    chunks.append(a)
                    got += a.size
                if got >= need:
                    break
            for f in res.resample(None):
                chunks.append(f.to_ndarray().reshape(-1))
        except av.error.FFmpegError:
            pass                                     # damaged end: keep what we have
    if not chunks:
        raise AudioError("No sound could be read.")
    x = np.concatenate(chunks).astype(np.float64)
    # film time 0 = the first video frame; the sound may start earlier or later
    a = int(round((start + v0 - (t0 or 0.0)) * ir))
    if a < 0:
        x = np.concatenate([np.zeros(-a), x])
        a = 0
    src = x[a:]
    # exact stretch from the integer rate ir to the real rate
    pos = np.arange(want) * (ir / rate)
    out = np.interp(pos, np.arange(src.size), src, right=0.0) if src.size else np.zeros(want)
    return out


def to_4bit(x: np.ndarray, gain_db: float = 0.0) -> np.ndarray:
    """Floats -1..1 -> levels 0..15 with normalisation and noise shaping."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.zeros(0, np.uint8)
    x = x - np.mean(x)
    peak = np.percentile(np.abs(x), 99.9)
    if peak > 1e-6:
        x = x * (0.98 / peak)
    x = x * 10 ** (gain_db / 20)
    v = np.clip((x + 1.0) * 7.5, 0.0, 15.0)
    out = np.empty(v.size, np.uint8)
    err = 0.0
    vl = v.tolist()
    for i, s in enumerate(vl):
        t = s - err                                  # first-order noise shaping
        q = int(t + 0.5)
        if q < 0:
            q = 0
        elif q > 15:
            q = 15
        err = q - t
        if err > 1.0:
            err = 1.0
        elif err < -1.0:
            err = -1.0
        out[i] = q
    return out


def pack(levels: np.ndarray) -> bytes:
    """Two 4-bit samples per byte, the first in the high nibble."""
    lv = np.asarray(levels, dtype=np.uint8)
    if lv.size & 1:
        lv = np.concatenate([lv, np.array([SILENCE], np.uint8)])
    return bytes((lv[0::2] << 4) | lv[1::2])


def unpack(data: bytes) -> np.ndarray:
    b = np.frombuffer(data, dtype=np.uint8)
    out = np.empty(b.size * 2, np.uint8)
    out[0::2] = b >> 4
    out[1::2] = b & 15
    return out


def samples_for_ticks(ticks: int, fps: int, period: int) -> int:
    """How many samples the C64 plays during `ticks` animation ticks."""
    return int(math.ceil(ticks * tick_cycles(fps) / period))


def prepare(path: str, start: float, ticks: int, fps: int, period: int,
            gain_db: float = 0.0) -> Optional[bytes]:
    """The packed 4-bit sound for an animation of `ticks` ticks."""
    n = samples_for_ticks(ticks, fps, period)
    x = load(path, start, n * period / SOURCE_CYCLES_PER_S, period)[:n]
    return pack(to_4bit(x, gain_db))
