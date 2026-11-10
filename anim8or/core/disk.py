"""The disk version: a D64 with the player and the animation data.

The player ("ANIM8OR") uploads a fast loader into the 1541 and streams the
data file ("ANIM8OR DATA") into a ring buffer while the film plays (see the
player, STEP 12). Black/white only (full or quarter blocks), no sound;
packers ACX, TURBO and DELTA.

The fast loader moves about 1.2 KB per second (1.1 to 1.4, measured in VICE
with a true 1541): enough for black/white (about 0.2 to 0.8 KB/s) and for
quarter blocks with ACX or DELTA; TURBO with quarter blocks needs more from
about 12 fps. The C64 spends about 650 cycles per byte on it, in the time it
does not draw. The speed check (speed_check) simulates the ring buffer.
"""

from __future__ import annotations

import math

from . import d64, prg

FORMAT_NAME = {0: "acx", 2: "turbo", 3: "delta"}
LOADER_BYTES_PER_S = 1200          # measured in VICE (true 1541): 1.1 to 1.4 KB/s
LOADER_CYCLES_PER_BYTE = 650       # C64 time per received byte (fitted: 1.4 KB/s)


class DiskError(Exception):
    pass


def player_key(crunch_mode: str, fmt: int) -> str:
    if crunch_mode not in ("bw", "quarter") or fmt not in FORMAT_NAME:
        raise DiskError("the disk version: black/white or quarter blocks with ACX, TURBO or DELTA")
    return f"disk_{FORMAT_NAME[fmt]}_{crunch_mode}"


def frame_bytes(frame_info: list, fmt: int) -> list[int]:
    """Bytes of every written frame (ACX: from its bits)."""
    if fmt == 0:
        return [math.ceil(fi[7] / 8) + 2 for fi in frame_info]
    return [fi[7] for fi in frame_info]


def player_blocks(crunch_mode: str, fmt: int) -> int:
    code, meta = prg._player_by_key(player_key(crunch_mode, fmt))
    return math.ceil((len(code) + 2) / d64.DATA_PER_SECTOR)


def capacity(crunch_mode: str = "bw", fmt: int = 0) -> int:
    """Bytes of animation data that fit on one disk."""
    return d64.capacity(player_blocks(crunch_mode, fmt))


def buffer_pages(crunch_mode: str, fmt: int, frame_info: list) -> tuple[int, int, int]:
    """(pages a frame needs, pages loaded before the film starts, pages of the ring)."""
    code, meta = prg._player_by_key(player_key(crunch_mode, fmt))
    t = meta["disk_patch"]
    ring = t["ring_hi"] - t["ring_lo"]
    biggest = max(frame_bytes(frame_info, fmt) or [256])
    need = math.ceil(biggest / 256) + 2
    if need > ring - 6:
        raise DiskError("a frame is too large for the buffer")
    return need, min(ring - 6, max(need * 2, 24)), ring


def speed_check(frame_info: list, crunch_mode: str, fmt: int, fps: int):
    """The speed simulation with the loader (speed.SpeedReport)."""
    from . import speed
    mode = crunch_mode if fmt == 0 else FORMAT_NAME[fmt] + "_" + crunch_mode
    _, prefill, ring = buffer_pages(crunch_mode, fmt, frame_info)
    # the ring keeps a few pages free (the page being read, the frame being drawn)
    return speed.check(frame_info, mode, fps, None,
                       disk=(LOADER_BYTES_PER_S, (ring - 4) * 256, prefill * 256,
                             LOADER_CYCLES_PER_BYTE))


def build_player(fps: int, crunch_mode: str, fmt: int, end_mode: int, frame_info: list,
                 first: tuple[int, int]) -> bytes:
    key = player_key(crunch_mode, fmt)
    code, meta = prg._player_by_key(key)
    mem = bytearray(code)
    for q in meta["fps_patches"]:
        if q["kind"] == "fps":
            mem[q["offset"]] = fps
        elif q["kind"] == "vsync_minus_fps":
            mem[q["offset"]] = meta["vsync_hz"] - fps
        elif q["kind"] == "endmode":
            mem[q["offset"]] = 1 if end_mode else 0
    t = meta["disk_patch"]
    need, prefill, _ = buffer_pages(crunch_mode, fmt, frame_info)
    mem[t["needpages"]] = need
    mem[t["prefill"]] = prefill
    mem[t["first_t"]] = first[0]
    mem[t["first_s"]] = first[1]
    return bytes([prg.LOAD_ADDRESS & 0xFF, prg.LOAD_ADDRESS >> 8]) + bytes(mem)


def build_d64(data: bytes, fps: int, crunch_mode: str, fmt: int, end_mode: int,
              frame_info: list, title: str = "ANIM8OR") -> bytes:
    """The complete .d64: the player (with the place of the data patched in) and the data."""
    return build(data, fps, crunch_mode, fmt, end_mode, frame_info, title)[0]


def build(data: bytes, fps: int, crunch_mode: str, fmt: int, end_mode: int,
          frame_info: list, title: str = "ANIM8OR") -> tuple[bytes, bytes, dict]:
    """(.d64 image, the player .prg on it, the values set in the player:
    needpages, prefill, first_t, first_s)."""
    blocks = player_blocks(crunch_mode, fmt)
    if len(data) > d64.capacity(blocks):
        raise DiskError(f"the film needs {len(data):,} bytes, the disk holds "
                        f"{d64.capacity(blocks):,}")
    # the player has the same size whatever is patched in: place it, then
    # patch in where the data file starts
    probe = build_player(fps, crunch_mode, fmt, end_mode, frame_info, (1, 0))
    img, placed = d64.build(probe, data, title)
    first = (placed.track, placed.sector)
    player = build_player(fps, crunch_mode, fmt, end_mode, frame_info, first)
    img, placed2 = d64.build(player, data, title)
    if (placed2.track, placed2.sector) != first:
        raise AssertionError("the data moved")
    need, prefill, _ = buffer_pages(crunch_mode, fmt, frame_info)
    return img, player, {"needpages": need, "prefill": prefill,
                         "first_t": first[0], "first_s": first[1]}


def data_rate(data_len: int, seconds: float) -> float:
    return data_len / max(seconds, 0.1)
