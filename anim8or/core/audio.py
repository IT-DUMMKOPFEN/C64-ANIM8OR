"""Sound for the EasyFlash cartridge: import, C64 timing and 4-bit samples.

The C64 plays the sound through the SID's master volume ($d418, 16 levels).
The player finds out which SID is in the C64: the old 6581 has a constant
level at its output, so the volume alone makes the sound; on the new 8580 it
switches on the "8580 digi fix" (all three voices output a constant level
that the volume scales) - without it the 8580 would be almost silent.

Measured with reSID-fp, the SID cannot do better than these 16 levels: the
known "8-bit" tricks (pulse width modulation, the filter and voice-3-off
bits switched together with the volume) gave no real gain in this model
(PWM was worse, the 32 combinations of volume and voice 3 only +3 dB).

So the gain must come from the sound itself (process()): high-pass (rumble
and hum), noise reduction (spectral gating), more treble (the C64 output
sounds dull), compression (quiet passages are lifted above the 4-bit steps),
normalisation, a gate that makes pauses really silent, and plain rounding to
16 levels. (Noise shaping, which moves the rounding noise to high
frequencies, is 4 dB worse here: at 4-8 kHz those frequencies are 2-4 kHz,
where the ear is most sensitive.) Silence is level 8 exactly, so pauses do
not hiss. The samples are stored two per byte.

TIMING. The player shows a new tick every 50/fps raster frames of 19656
cycles; on the C64 (985248 cycles per second) the film therefore runs a tiny
bit faster than in the source (0.25 %). The sound is taken at the same speed:
sample j is played at cycle j * period and stands for the source time
start + j * period / 982800 s. Picture and sound use the same clock and stay
in step for any length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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


# The output level of the 16 volume settings, measured with reSID-fp (0..1):
# the 6581 without, the 8580 with the digi fix. For the preview.
SID_LEVELS = {
    "6581": (0.0, 0.0849, 0.1669, 0.2462, 0.3226, 0.3962, 0.4674, 0.5362, 0.6025,
             0.6662, 0.7276, 0.7867, 0.8434, 0.8979, 0.95, 1.0),
    "8580": (0.0, 0.0696, 0.1389, 0.2077, 0.2756, 0.3433, 0.4105, 0.4773, 0.5439,
             0.61, 0.6754, 0.7409, 0.8059, 0.8711, 0.9355, 1.0),
}

HIGHPASS = (0, 60, 120, 250)        # Hz; 0 = off


@dataclass(frozen=True)
class SoundFx:
    """How the sound is prepared before it becomes 4-bit samples."""
    volume_db: float = 0.0          # -12 .. +12, after normalising
    normalize: bool = True          # the loudest part (99.9 %) to full scale
    compress: int = 50              # 0 .. 100: lift quiet passages
    denoise: int = 0                # 0 .. 100: noise reduction (spectral gating)
    highpass: int = 60              # Hz (HIGHPASS), removes rumble and hum
    treble_db: float = 3.0          # 0 .. 9: more treble above about 1.5 kHz
    gate: bool = True               # pauses become real silence (no hiss)

    def __post_init__(self):
        if not -24 <= self.volume_db <= 24 or not 0 <= self.compress <= 100 \
                or not 0 <= self.denoise <= 100 or self.highpass not in HIGHPASS \
                or not 0 <= self.treble_db <= 12:
            raise ValueError("bad sound settings")


RAW_FX = SoundFx(volume_db=0.0, normalize=True, compress=0, denoise=0, highpass=0,
                 treble_db=0.0, gate=False)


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


def _stft(x: np.ndarray, n: int, hop: int) -> np.ndarray:
    pad = np.concatenate([np.zeros(n), x, np.zeros(n + hop)])
    frames = (pad.size - n) // hop + 1
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(pad[idx] * np.hanning(n), axis=1)


def _istft(X: np.ndarray, n: int, hop: int, length: int) -> np.ndarray:
    w = np.hanning(n)
    frames = X.shape[0]
    out = np.zeros(hop * (frames - 1) + n)
    norm = np.zeros_like(out)
    y = np.fft.irfft(X, n=n, axis=1) * w
    for i in range(frames):                       # (frames are few: hop = n / 4)
        out[i * hop:i * hop + n] += y[i]
        norm[i * hop:i * hop + n] += w * w
    out /= np.maximum(norm, 1e-9)
    return out[n:n + length]


def _spectral(x: np.ndarray, rate: float, fx: SoundFx) -> np.ndarray:
    """High-pass, treble and noise reduction, in the frequency domain."""
    if not fx.highpass and not fx.treble_db and not fx.denoise:
        return x
    n = 256 if rate < 12000 else 512
    hop = n // 4
    X = _stft(x, n, hop)
    f = np.fft.rfftfreq(n, 1 / rate)
    g = np.ones(f.size)
    if fx.highpass:
        g *= np.clip((f / fx.highpass) ** 2, 0, 1)            # 12 dB per octave
    if fx.treble_db:
        t = np.clip((f - 800) / 1700, 0, 1)                    # 0.8 .. 2.5 kHz
        g *= 1 + (10 ** (fx.treble_db / 20) - 1) * t * t * (3 - 2 * t)
    X = X * g[None, :]
    if fx.denoise:
        p = np.abs(X) ** 2
        # the noise floor: the 15 % percentile of a noise bin's power is 0.16
        # times its mean (exponential distribution)
        noise = np.percentile(p, 15, axis=0)[None, :] / 0.1625
        k = 1 + 3 * fx.denoise / 100                           # how hard
        floor = 10 ** (-(6 + 14 * fx.denoise / 100) / 20)      # -6 .. -20 dB
        mask = np.clip(1 - k * noise / np.maximum(p, 1e-12), floor, 1)
        # smooth in time: no "musical noise"
        for i in range(1, mask.shape[0]):
            mask[i] = np.maximum(mask[i], 0.6 * mask[i - 1])
        X = X * mask
    return _istft(X, n, hop, x.size)


def _block_rms(x: np.ndarray, block: int) -> np.ndarray:
    m = x.size // block * block
    b = x[:m].reshape(-1, block)
    r = np.sqrt(np.mean(b * b, axis=1))
    if x.size > m:
        r = np.append(r, np.sqrt(np.mean(x[m:] ** 2)))
    return r


def _smooth(env: np.ndarray, attack: float, release: float) -> np.ndarray:
    out = np.empty_like(env)
    e = env[0] if env.size else 0.0
    for i, v in enumerate(env.tolist()):
        e = e + (v - e) * (attack if v > e else release)
        out[i] = e
    return out


def process(x: np.ndarray, period: int, fx: SoundFx = SoundFx()) -> np.ndarray:
    """The sound (floats, one value per C64 sample) made ready for 4 bit:
    filters, noise reduction, compression, normalising, volume, gate.
    Returns floats -1..1."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    rate = CPU_HZ / period
    x = x - np.mean(x)
    x = _spectral(x, rate, fx)
    block = max(1, int(rate * 0.005))                          # 5 ms
    if fx.compress:
        env = _block_rms(x, block)
        env = _smooth(env, 0.5, 0.03)                          # fast up, slow down
        peak = max(np.percentile(env, 99.5), 1e-9)
        lvl = 20 * np.log10(np.maximum(env / peak, 1e-6))      # dB below the loud parts
        s = fx.compress / 100
        thr = -6 - 18 * s
        ratio = 1 + 5 * s
        gain_db = np.where(lvl > thr, -(lvl - thr) * (1 - 1 / ratio), 0.0)
        gain_db += (-thr) * (1 - 1 / ratio)                    # make-up: quiet parts up
        gain_db = np.minimum(gain_db, 24 * s)                  # never more than this
        gain_db[lvl < -55] = 0                                 # (do not lift the noise)
        g = 10 ** (gain_db / 20)
        pos = (np.arange(g.size) + 0.5) * block
        x = x * np.interp(np.arange(x.size), pos, g)
    if fx.normalize:
        peak = np.percentile(np.abs(x), 99.9)
        if peak > 1e-6:
            x = x * (0.98 / peak)
    x = x * 10 ** (fx.volume_db / 20)
    if fx.gate:
        env = _smooth(_block_rms(x, block), 0.5, 0.2)
        thr = max(np.percentile(np.abs(x), 99.9), 1e-6) * 10 ** (-48 / 20)
        open_ = (env > thr).astype(float)
        # hold open for 100 ms after the sound, fade in 10 ms
        hold = max(1, int(0.1 * rate / block))
        open_ = np.convolve(open_, np.ones(hold), mode="full")[:open_.size] > 0
        g = _smooth(open_.astype(float), 0.5, 0.5)
        pos = (np.arange(g.size) + 0.5) * block
        x = x * np.interp(np.arange(x.size), pos, g)
    return np.clip(x, -1.0, 1.0)


def to_4bit(x: np.ndarray, gain_db: float = 0.0) -> np.ndarray:
    """Floats -1..1 (from process()) -> levels 0..15. Plain rounding, silence
    is exactly level 8."""
    x = np.asarray(x, dtype=np.float64) * 10 ** (gain_db / 20)
    if x.size == 0:
        return np.zeros(0, np.uint8)
    return np.clip(np.floor(8 + 7.75 * x + 0.5), 0, 15).astype(np.uint8)    # all 16 levels


def preview(levels: np.ndarray, period: int, sid: str = "8580",
            rate: int = 44100) -> np.ndarray:
    """What the C64 plays: the 16 levels of the SID (measured), held for one
    sample period each, at `rate` Hz, as floats -1..1."""
    lv = np.asarray(SID_LEVELS[sid])[np.asarray(levels, np.int64)]
    t = np.arange(int(len(lv) * period / CPU_HZ * rate)) * (CPU_HZ / period / rate)
    y = lv[np.minimum(t.astype(np.int64), len(lv) - 1)]
    y = y - y.mean()
    # the C64's audio output: a gentle low-pass (about 12 kHz)
    a = math.exp(-2 * math.pi * 12000 / rate)
    taps = (1 - a) * a ** np.arange(48)                # (a^48 is nothing)
    out = np.convolve(y, taps)[:y.size]
    return np.clip(out * 1.6, -1, 1)


def wav_bytes(y: np.ndarray, rate: int = 44100) -> bytes:
    """Floats -1..1 -> a mono 16-bit WAV file."""
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(y, -1, 1) * 32000).astype("<i2").tobytes())
    return buf.getvalue()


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


def prepare_levels(path: str, start: float, ticks: int, fps: int, period: int,
                   fx: SoundFx = SoundFx()) -> np.ndarray:
    """The 4-bit levels (0..15) for an animation of `ticks` ticks."""
    n = samples_for_ticks(ticks, fps, period)
    x = load(path, start, n * period / SOURCE_CYCLES_PER_S, period)[:n]
    return to_4bit(process(x, period, fx))


def prepare(path: str, start: float, ticks: int, fps: int, period: int,
            fx: SoundFx = SoundFx()) -> Optional[bytes]:
    """The packed 4-bit sound for an animation of `ticks` ticks."""
    return pack(prepare_levels(path, start, ticks, fps, period, fx))
