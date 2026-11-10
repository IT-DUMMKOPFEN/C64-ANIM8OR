"""TURBO - a fast, byte-aligned video format for high frame rates.

ACX squeezes every bit, but the 6502 pays for it: a bit reader, gamma codes
and the change list cost time on every frame. TURBO is made for speed (and
for the EasyFlash, where memory is plentiful): everything is whole bytes,
the C64 only ever copies the cells that are different on the screen it
draws into.

Double buffering: frame k is drawn into the hidden screen, which still shows
frame k-2. So the data of frame k holds exactly the cells where frame k
differs from frame k-2 (the encoder simulates both screens). The first two
frames after the start are complete.

A frame:

    H                   1..255: the frame stays H ticks; 0 = END of the film
    spans ...           until the byte 255

A span starts with a byte S:

    0..252  skip S cells, then a byte N and the cells:
            N = number of cells (black/white: a multiple of 8, else of 2)
            black/white: N/8 bytes, 8 cells each (bit 7 first, 1 = block)
            other modes: N/2 bytes, 2 cells each (high nibble first)
    253     (EasyFlash) continue reading at $8000 of the next bank
    254     skip 128 cells, read the next S
    255     end of the frame

Spans that are close together are joined (copying a few unchanged cells
again is cheaper than a new span). The cells of a span never cross a bank
border on the EasyFlash (253 is put in front instead).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

MODES = ("bw", "quarter", "grey", "colour")
SYMBOLS = {"bw": 2, "quarter": 16, "grey": 5, "colour": 16}
CELLS = 1000
MAX_TICKS = 255
BANK = 16384

S_BANK = 253
S_SKIP = 254
S_END = 255
SKIP_STEP = 128
MAX_S = 252


def unit(mode: str) -> int:
    """Cells per payload byte."""
    return 8 if mode == "bw" else 2


def max_n(mode: str) -> int:
    return 248 if mode == "bw" else 254


def join_gap(mode: str) -> int:
    """Join two spans if at most this many unchanged cells lie between them."""
    return 16 if mode == "bw" else 6


@dataclass
class TurboStats:
    frames: int = 0
    hold_frames: int = 0
    cells: int = 0
    spans: int = 0
    # per written frame: (ticks, spans, cells, payload bytes, 0, 0, 0, bytes) -
    # the same shape as the ACX frame_info, for the speed check
    frame_info: list = field(default_factory=list)


def pack_cells(vals: np.ndarray, mode: str) -> bytes:
    if mode == "bw":
        return np.packbits(vals.astype(np.uint8) & 1).tobytes()
    v = vals.astype(np.uint8)
    return ((v[0::2] << 4) | v[1::2]).astype(np.uint8).tobytes()


def spans_of(diff: np.ndarray, mode: str) -> list[tuple[int, int]]:
    """(start, length) of the spans that cover all changed cells."""
    idx = np.flatnonzero(diff)
    if idx.size == 0:
        return []
    u, mx, gap = unit(mode), max_n(mode), join_gap(mode)
    out = []
    i = 0
    while i < idx.size:
        a = int(idx[i])
        end = a + 1                                  # exclusive
        i += 1
        while i < idx.size:
            nxt = int(idx[i])
            if nxt - end > gap:
                break
            if -(-(nxt + 1 - a) // u) * u > mx:
                break
            end = nxt + 1
            i += 1
        n = -(-(end - a) // u) * u
        if a + n > 1024:                            # (never: 1000 + 7)
            raise AssertionError
        out.append((a, n))
    return out


@dataclass
class Turbo:
    """Encodes frames one by one: add_frame() for every frame, then finish().
    bank: EasyFlash bank size (cells of a span never cross a bank), or None."""

    mode: str = "bw"
    bank: int | None = None
    stats: TurboStats = field(default_factory=TurboStats)
    _out: bytearray = field(default_factory=bytearray)
    _bufs: list = field(default_factory=lambda: [None, None])
    _k: int = 0
    _pending: np.ndarray | None = None
    _ticks: int = 0
    _finished: bool = False

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"TURBO: unknown mode {self.mode}")
        self.top = SYMBOLS[self.mode] - 1

    def _as_array(self, frame) -> np.ndarray:
        if isinstance(frame, np.ndarray):
            a = frame.astype(np.uint8).reshape(-1)
        else:
            a = np.frombuffer(b"".join(bytes(r) for r in frame), dtype=np.uint8)
        if a.size != CELLS:
            raise ValueError("a frame must have 1000 cells")
        if int(a.max(initial=0)) > self.top:
            raise ValueError(f"cell values must be 0..{self.top}")
        return a

    def add_frame(self, frame) -> None:
        if self._finished:
            raise RuntimeError("already finished")
        a = self._as_array(frame)
        if self._pending is not None and np.array_equal(a, self._pending) \
                and self._ticks < MAX_TICKS:
            self._ticks += 1
            self.stats.hold_frames += 1
            return
        self._flush()
        self._pending = a
        self._ticks = 1

    def _byte(self, b: int) -> None:
        self._out.append(b)

    def _flush(self) -> None:
        a = self._pending
        if a is None:
            return
        out = self._out
        start_len = len(out)
        self._byte(self._ticks)
        buf = self._bufs[self._k & 1]
        diff = np.ones(CELLS, bool) if buf is None else a != buf
        spans = spans_of(diff, self.mode)
        padded = np.zeros(1024, np.uint8)
        padded[:CELLS] = a
        pos = 0
        payload_bytes = 0
        cells = 0
        for s, n in spans:
            skip = s - pos
            while skip > MAX_S:
                self._byte(S_SKIP)
                skip -= SKIP_STEP
            nbytes = n // unit(self.mode)
            if self.bank:
                here = len(out) + 2                   # where the cells start
                if here // self.bank != (here + nbytes - 1) // self.bank:
                    self._byte(S_BANK)
                    out.extend(b"\0" * (-len(out) % self.bank))
            self._byte(skip)
            self._byte(n)
            out.extend(pack_cells(padded[s:s + n], self.mode))
            pos = s + n
            payload_bytes += nbytes
            cells += n
        self._byte(S_END)
        st = self.stats
        st.frames += 1
        st.cells += cells
        st.spans += len(spans)
        st.frame_info.append((self._ticks, len(spans), cells, payload_bytes, 0, 0, 0,
                              len(out) - start_len))
        self._bufs[self._k & 1] = a
        self._k += 1
        self._pending = None

    def size_if_finished(self) -> int:
        if self._finished:
            return len(self._out)
        # a rough upper bound for the pending frame is not needed: the frame is
        # encoded when the next one differs; count it as a full frame
        extra = 0
        if self._pending is not None:
            extra = 2 + CELLS // unit(self.mode) + 2 * (CELLS // max_n(self.mode) + 1)
        return len(self._out) + extra + 1

    def finish(self) -> bytes:
        if not self._finished:
            self._flush()
            self._byte(0)                             # END
            self._finished = True
        return bytes(self._out)


def crunch(frames: Iterable, mode: str = "bw", bank: int | None = None) -> tuple[bytes, TurboStats]:
    t = Turbo(mode=mode, bank=bank)
    for f in frames:
        t.add_frame(f)
    return t.finish(), t.stats


def max_frames_that_fit(frames: Iterable, limit: int, mode: str = "bw",
                        bank: int | None = None) -> int:
    t = Turbo(mode=mode, bank=bank)
    n = 0
    for f in frames:
        t.add_frame(f)
        if t.size_if_finished() > limit:
            return n
        n += 1
    return n


class DecodeError(ValueError):
    pass


def decode(data: bytes, mode: str = "bw", bank: int | None = None):
    """Reference decoder, does what the C64 player does.
    Returns [(frame (1000 values), ticks)] in order."""
    bufs = [np.zeros(1024, np.int16) - 1, np.zeros(1024, np.int16) - 1]
    out = []
    p = 0
    k = 0
    u = unit(mode)

    def rd():
        nonlocal p
        if p >= len(data):
            raise DecodeError("data ends too early")
        b = data[p]
        p += 1
        return b

    while True:
        h = rd()
        if h == 0:
            return out
        buf = bufs[k & 1]
        pos = 0
        while True:
            s = rd()
            if s == S_END:
                break
            if s == S_SKIP:
                pos += SKIP_STEP
                continue
            if s == S_BANK:
                if not bank:
                    raise DecodeError("bank code in program data")
                p = (p + bank - 1) // bank * bank if p % bank else p
                continue
            pos += s
            n = rd()
            if n == 0 or n % u:
                raise DecodeError("bad span length")
            nb = n // u
            if bank and p // bank != (p + nb - 1) // bank:
                raise DecodeError("span crosses a bank")
            raw = np.frombuffer(data[p:p + nb], np.uint8)
            p += nb
            if mode == "bw":
                vals = np.unpackbits(raw)
            else:
                vals = np.empty(nb * 2, np.uint8)
                vals[0::2] = raw >> 4
                vals[1::2] = raw & 15
            if pos + n > 1024:
                raise DecodeError("span beyond the screen")
            buf[pos:pos + n] = vals
            pos += n
        if (buf[:CELLS] < 0).any():
            raise DecodeError("cells never drawn")
        out.append((buf[:CELLS].astype(np.uint8).copy(), h))
        k += 1


def expand(decoded) -> list[bytes]:
    """One entry (1000 bytes) per animation frame, holds repeated."""
    out = []
    for frame, ticks in decoded:
        out.extend([frame.tobytes()] * ticks)
    return out
