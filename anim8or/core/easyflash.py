"""The EasyFlash cartridge (.crt): data stream, cartridge image, checks.

LAYOUT. Bank 0 holds the start code (ROMH, runs in Ultimax mode after reset)
and the player (ROML, copied to $0801). The animation data starts in bank 1
at $8000 and runs through $8000-$bfff of every bank up to bank 63:
63 x 16 KB = 1,032,192 bytes.

WITHOUT SOUND the data is the same ACX bit stream as in a .prg.

WITH SOUND the data is a sequence of byte-aligned records:
    $01 frame       a frame (header + tokens), padded to a whole byte
    $02 n bytes     n (1..256, 0 = 256) bytes of samples, two 4-bit samples each
    $03             START: the clock (raster interrupt) and the sound begin
    $00             END
The player handles them one after the other: a frame waits until the hidden
screen is free, samples wait for space in the 8 KB ring buffer. The order of
the records is planned on the C64's own clock:
    frame f       when frame f-1 goes on screen (it can be drawn from then on)
    samples       LEAD samples before they are played
The samples for the first LEAD are put before the first frame and START, so
the ring buffer is filled before anything plays.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache

from . import audio, cruncher
from .prg import RESOURCES

BANK_SIZE = 0x4000
CHIP_SIZE = 0x2000
DATA_BANKS = 63
DATA_LIMIT = DATA_BANKS * BANK_SIZE          # 1,032,192 bytes

REC_END, REC_FRAME, REC_AUDIO, REC_START = 0, 1, 2, 3
RING_SAMPLES = 0x2000                        # $2000-$3fff
LEAD_SAMPLES = 4096                          # samples in the ring ahead of the NMI


class EasyFlashError(Exception):
    pass


@lru_cache(maxsize=16)
def _bank0(mode: str, sound: bool) -> tuple[bytes, dict]:
    name = f"player_{'efs' if sound else 'ef'}_{mode}"
    data = (RESOURCES / f"{name}.bin").read_bytes()
    meta = json.loads((RESOURCES / f"{name}.json").read_text(encoding="utf-8"))
    if len(data) != 2 * CHIP_SIZE:
        raise RuntimeError(f"{name}.bin must be 16 KB")
    return data, meta


# ---------------------------------------------------------------------------
# the data stream
# ---------------------------------------------------------------------------

@dataclass
class Stream:
    data: bytes
    frames: int
    ticks: int
    video_bytes: int
    audio_bytes: int


def video_stream(cells, mode: str) -> Stream:
    """Without sound: the plain ACX stream."""
    data, st = cruncher.crunch(cells, mode)
    ticks = len(cells)
    return Stream(data, st.frames, ticks, len(data), 0)


def sound_stream(cells, mode: str, fps: int, sound: bytes, period: int) -> Stream:
    """With sound: frames and sample blocks as records, in the planned order.

    sound: packed 4-bit samples (two per byte) for the whole animation.
    """
    frames = cruncher.crunch_frames(cells, mode)
    tick = audio.tick_cycles(fps)
    # (time in cycles, order, record bytes)
    events: list[tuple[float, int, bytes]] = []
    start_tick = 0
    starts = []
    for data, ticks in frames:
        starts.append(start_tick)
        start_tick += ticks
    total_ticks = start_tick
    lead = LEAD_SAMPLES * period
    pre: list[bytes] = []
    for b0 in range(0, len(sound), 256):
        chunk = sound[b0:b0 + 256]
        rec = bytes([REC_AUDIO, len(chunk) & 0xFF]) + chunk
        t = 2 * b0 * period - lead
        if t < 0:
            pre.append(rec)
        else:
            events.append((t, 1, rec))
    for f in range(1, len(frames)):
        events.append((starts[f - 1] * tick, 0, bytes([REC_FRAME]) + frames[f][0]))
    events.sort(key=lambda e: (e[0], e[1]))
    out = bytearray()
    for rec in pre:
        out += rec
    if frames:
        out += bytes([REC_FRAME]) + frames[0][0]
    out.append(REC_START)
    for _, _, rec in events:
        out += rec
    out.append(REC_END)
    vbytes = sum(len(d) + 1 for d, _ in frames)
    return Stream(bytes(out), len(frames), total_ticks, vbytes, len(sound))


def decode_sound_stream(data: bytes, mode: str) -> tuple[list[tuple[bytes, int]], bytes, list]:
    """Reference decoder: (frames with ticks, sound bytes, record order)."""
    pos = 0
    frames: list = []
    snd = bytearray()
    order = []
    prev = None
    while True:
        if pos >= len(data):
            raise EasyFlashError("stream ends without END")
        tag = data[pos]
        pos += 1
        order.append(tag)
        if tag == REC_END:
            return frames, bytes(snd), order
        if tag == REC_START:
            continue
        if tag == REC_AUDIO:
            n = data[pos] or 256
            snd += data[pos + 1:pos + 1 + n]
            pos += 1 + n
            continue
        if tag == REC_FRAME:
            f, ticks, used = cruncher.decode_frame(data[pos:], prev, mode)
            frames.append((f, ticks))
            prev = f
            pos += used
            continue
        raise EasyFlashError(f"unknown record {tag}")


def estimate_size(video_bytes: int, frames: int, ticks: int, fps: int,
                  period: int | None) -> int:
    """Bytes of a stream with sound. video_bytes: the frames with their record byte."""
    if not period:
        return video_bytes
    samples = audio.samples_for_ticks(ticks, fps, period)
    sbytes = (samples + 1) // 2
    return video_bytes + sbytes + 2 * math.ceil(sbytes / 256) + 2


# ---------------------------------------------------------------------------
# the cartridge image
# ---------------------------------------------------------------------------

def crt_name(title: str) -> bytes:
    s = "".join(ch for ch in title.upper() if " " <= ch <= "_")[:32] or "ANIM8OR"
    return s.encode("ascii")


def _chip(bank: int, address: int, data: bytes) -> bytes:
    if len(data) != CHIP_SIZE:
        raise ValueError("a chip has 8 KB")
    return (b"CHIP" + (0x2010).to_bytes(4, "big") + (2).to_bytes(2, "big")
            + bank.to_bytes(2, "big") + address.to_bytes(2, "big")
            + CHIP_SIZE.to_bytes(2, "big") + data)


def padded_data(data: bytes) -> bytes:
    """The data padded with $ff to whole banks (as NAME_data.bin)."""
    banks = max(1, math.ceil(len(data) / BANK_SIZE))
    return data + b"\xff" * (banks * BANK_SIZE - len(data))


def player_bank0(mode: str, sound: bool, fps: int, end_mode: int = 1,
                 period: int = audio.RATES["8k"]) -> tuple[bytes, bytes]:
    """(ROML, ROMH) of bank 0 with the frame rate, end mode and timer patched in."""
    bank0, meta = _bank0(mode, sound)
    if not meta["fps_min"] <= fps <= meta["fps_max"]:
        raise ValueError("frame rate out of range")
    roml = bytearray(bank0[:CHIP_SIZE])
    for p in meta["fps_patches"]:
        if p["kind"] == "fps":
            roml[p["offset"]] = fps
        elif p["kind"] == "vsync_minus_fps":
            roml[p["offset"]] = meta["vsync_hz"] - fps
        elif p["kind"] == "endmode":
            roml[p["offset"]] = 1 if end_mode else 0
    if sound:
        t = meta["timer_patch"]
        roml[t["lo"]] = (period - 1) & 0xFF
        roml[t["hi"]] = (period - 1) >> 8
    return bytes(roml), bank0[CHIP_SIZE:]


def build_crt(data: bytes, mode: str, fps: int, sound: bool = False,
              period: int = audio.RATES["8k"], end_mode: int = 1,
              title: str = "ANIM8OR") -> bytes:
    """The complete .crt image."""
    if len(data) > DATA_LIMIT:
        raise EasyFlashError(f"data too large for the EasyFlash: {len(data)} > {DATA_LIMIT}")
    roml, romh = player_bank0(mode, sound, fps, end_mode, period)
    name = crt_name(title)
    head = (b"C64 CARTRIDGE   " + (0x40).to_bytes(4, "big") + b"\x01\x00"
            + (32).to_bytes(2, "big") + b"\x01\x00" + bytes(6) + name.ljust(32, b"\x00"))
    out = bytearray(head)
    out += _chip(0, 0x8000, roml)
    out += _chip(0, 0xA000, romh)
    d = padded_data(data)
    for b in range(len(d) // BANK_SIZE):
        out += _chip(b + 1, 0x8000, d[b * BANK_SIZE:b * BANK_SIZE + CHIP_SIZE])
        out += _chip(b + 1, 0xA000, d[b * BANK_SIZE + CHIP_SIZE:(b + 1) * BANK_SIZE])
    return bytes(out)


def read_crt(crt: bytes) -> dict:
    """{(bank, address): 8 KB} from a .crt (used by the tests)."""
    if crt[:16] != b"C64 CARTRIDGE   ":
        raise EasyFlashError("not a CRT file")
    hl = int.from_bytes(crt[16:20], "big")
    if int.from_bytes(crt[22:24], "big") != 32:
        raise EasyFlashError("not an EasyFlash image")
    pos = hl
    chips = {}
    while pos < len(crt):
        if crt[pos:pos + 4] != b"CHIP":
            raise EasyFlashError("bad CHIP packet")
        ln = int.from_bytes(crt[pos + 4:pos + 8], "big")
        bank = int.from_bytes(crt[pos + 10:pos + 12], "big")
        addr = int.from_bytes(crt[pos + 12:pos + 14], "big")
        size = int.from_bytes(crt[pos + 14:pos + 16], "big")
        chips[(bank, addr)] = crt[pos + 16:pos + 16 + size]
        pos += ln
    return chips
