"""Reference decoder for the C64-ANIM8OR data format version 3.

Does exactly what the C64 player does, in Python. Used to check every export
(the packed data must decode to the original frames) and by the tests.
"""

from __future__ import annotations

from .packer import (CMD_COPY, CMD_END, CMD_HOLD, CMD_REP, CMD_SAME, SCR_H,
                     SCR_W)

CELLS = SCR_W * SCR_H


class DecodeError(ValueError):
    pass


def _nibbles(data: bytes):
    for b in data:
        yield b >> 4
        yield b & 15


def decode(data: bytes) -> list[tuple[bytes, int]]:
    """Decode packed data.

    Returns a list of (frame, extra_ticks): frame is 1000 bytes (0/1, row by
    row), extra_ticks is how many more ticks it stays on screen (HOLD).
    Decoding stops at LOOP.
    """
    it = _nibbles(data)

    def nx() -> int:
        try:
            return next(it)
        except StopIteration:
            raise DecodeError("data ends without LOOP") from None

    out: list[list] = []
    cur = bytearray()
    last: bytes | None = None
    while True:
        if len(cur) % SCR_W:
            raise DecodeError("row not complete")
        t = nx()
        if t == 0xF:
            c = nx()
            if c == CMD_END:
                if len(cur) != CELLS:
                    raise DecodeError(f"frame has {len(cur)} cells, expected {CELLS}")
                last = bytes(cur)
                out.append([last, 0])
                cur = bytearray()
                continue
            if c == CMD_HOLD:
                x = nx() * 16 + nx()
                if cur:
                    raise DecodeError("HOLD inside a frame")
                if x == 0:
                    return [(f, t) for f, t in out]
                if not out:
                    raise DecodeError("HOLD before the first frame")
                out[-1][1] += x
                continue
            if c == CMD_SAME:
                n = nx() + 1
                if last is None:
                    raise DecodeError("SAME in the first frame")
                s = len(cur)
                cur += last[s:s + SCR_W * n]
                if len(cur) > CELLS:
                    raise DecodeError("SAME beyond row 24")
                continue
            if c == CMD_COPY:
                x = nx() * 16 + nx()
                if last is None or x >= SCR_H:
                    raise DecodeError("bad COPY")
                cur += last[x * SCR_W:(x + 1) * SCR_W]
                continue
            if c == CMD_REP:
                n = nx() + 1
                if len(cur) < SCR_W:
                    raise DecodeError("REPEAT in row 0")
                cur += cur[-SCR_W:] * n
                if len(cur) > CELLS:
                    raise DecodeError("REPEAT beyond row 24")
                continue
            if c > 10:
                raise DecodeError("bad first run")
            length = 30 + c
        elif t == 0xE:
            length = 14 + nx()
        else:
            length = t
        row = bytearray([0]) * length
        colour = 1
        while len(row) < SCR_W:
            m = nx()
            if m < 14:
                n = m + 1
            elif m == 14:
                n = 15 + nx()
            else:
                n = 31 + nx()
            row += bytes([colour]) * n
            colour ^= 1
        if len(row) != SCR_W:
            raise DecodeError(f"row has {len(row)} cells")
        cur += row
        if len(cur) > CELLS:
            raise DecodeError("too many rows")


def expand(decoded: list[tuple[bytes, int]]) -> list[bytes]:
    """One entry per displayed frame tick (HOLD repeats expanded)."""
    out = []
    for frame, extra in decoded:
        out += [frame] * (1 + extra)
    return out
