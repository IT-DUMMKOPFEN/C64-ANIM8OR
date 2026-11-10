"""The EasyFlash cartridge (.crt): data layout, cartridge image, checks.

LAYOUT. Bank 0 holds the start code (ROMH, runs in Ultimax mode after reset)
and the player (ROML, copied to $0801). The picture data starts in bank 1 at
$8000 and runs through $8000-$bfff of every bank; it is the same ACX stream
as in a .prg (or the nibble packer's stream). With sound, the samples follow
in their own banks, from the next bank on: two 4-bit samples per byte. The
NMI reads them straight from the cartridge, so the sound never depends on
how fast the picture is decoded. Banks 1-63 hold 63 x 16 KB = 1,032,192 bytes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache

from . import audio
from .prg import RESOURCES

BANK_SIZE = 0x4000
CHIP_SIZE = 0x2000
DATA_BANKS = 63
DATA_LIMIT = DATA_BANKS * BANK_SIZE          # 1,032,192 bytes



class EasyFlashError(Exception):
    pass


FORMAT_LETTER = {0: "", 1: "n", 2: "t", 3: "d", 4: "h"}


@lru_cache(maxsize=16)
def _bank0(mode: str, sound: bool, nibble: int = 0) -> tuple[bytes, dict]:
    """mode: bw, quarter, grey, colour, petscii. nibble: the data format -
    0 = ACX, 1 (True) = the nibble packer (bw / quarter), 2 = TURBO."""
    name = f"player_ef{FORMAT_LETTER[int(nibble)]}{'s' if sound else ''}_{mode}"
    data = (RESOURCES / f"{name}.bin").read_bytes()
    meta = json.loads((RESOURCES / f"{name}.json").read_text(encoding="utf-8"))
    if len(data) != 2 * CHIP_SIZE:
        raise RuntimeError(f"{name}.bin must be 16 KB")
    return data, meta


# ---------------------------------------------------------------------------
# picture + sound
# ---------------------------------------------------------------------------

def banks_for(n: int) -> int:
    return (n + BANK_SIZE - 1) // BANK_SIZE


def total_size(video: int, sound: int) -> int:
    """Bytes the cartridge needs for picture and sound (sound starts on a new bank)."""
    if not sound:
        return video
    return banks_for(video) * BANK_SIZE + sound


@dataclass
class Layout:
    data: bytes                 # everything from bank 1 on (picture, padding, sound)
    sound_bank: int = 0         # first bank of the sound (0 = no sound)
    end_bank: int = 0           # the page behind the last sample
    end_hi: int = 0


def layout(video: bytes, sound: bytes | None) -> Layout:
    if not sound:
        return Layout(video)
    vb = max(1, banks_for(len(video)))
    snd = sound + bytes([0x88]) * (-len(sound) % 256)        # whole pages (silence)
    data = video + b"\xff" * (vb * BANK_SIZE - len(video)) + snd
    end = len(snd)
    return Layout(data, 1 + vb, 1 + vb + end // BANK_SIZE, 0x80 + (end % BANK_SIZE) // 256)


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
                 period: int = audio.RATES["8k"], lay: Layout | None = None,
                 nibble: bool = False, look: dict | None = None) -> tuple[bytes, bytes]:
    """(ROML, ROMH) of bank 0 with frame rate, end mode, timer and sound banks patched in."""
    bank0, meta = _bank0(mode, sound, nibble)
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
    from .prg import apply_look
    apply_look(roml, meta, look)
    if sound:
        t = meta["sound_patch"]
        roml[t["timer_lo"]] = (period - 1) & 0xFF
        roml[t["timer_hi"]] = (period - 1) >> 8
        if lay is not None:
            roml[t["abank0"]] = lay.sound_bank
            roml[t["aend_bank"]] = lay.end_bank
            roml[t["aend_hi"]] = lay.end_hi
    return bytes(roml), bank0[CHIP_SIZE:]


def build_crt(video: bytes, mode: str, fps: int, sound: bytes | None = None,
              period: int = audio.RATES["8k"], end_mode: int = 1,
              title: str = "ANIM8OR", nibble: bool = False,
              look: dict | None = None) -> bytes:
    """The complete .crt image. sound: packed 4-bit samples (None = no sound).
    nibble: the format of the video - 0 = ACX, 1 (True) = the nibble packer's data
    (format v3 for bw, v4 for quarter), 2 = TURBO."""
    lay = layout(video, sound)
    data = lay.data
    if len(data) > DATA_LIMIT:
        raise EasyFlashError(f"data too large for the EasyFlash: {len(data)} > {DATA_LIMIT}")
    roml, romh = player_bank0(mode, bool(sound), fps, end_mode, period, lay, nibble, look)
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
