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

DELTA (delta=True) is TURBO against the frame just before: before a frame is
drawn, the player copies the spans of the last frame from the visible into
the hidden screen (as ACX does), so the data only holds what changed since
the last frame - about 30 % less than TURBO. It also has runs of one value:

    252         skip S cells (next byte), then N cells (next byte) all of
                the value V (next byte: the symbol, PETSCII the byte itself)

PETSCII: a frame has 2000 cells - 1000 characters (one byte per cell), then
1000 colours (two per byte); a span lies in one of the two. The colour RAM
is updated when the screen is switched, from the colour spans of the frame:
so these also hold the colours that differ from the frame just before
(not only from the frame before last). PETSCII in one colour: 1000
characters, one byte each.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

MODES = ("bw", "quarter", "grey", "colour", "petscii", "petscii_mono")
SYMBOLS = {"bw": 2, "quarter": 16, "grey": 5, "colour": 16, "petscii": 256,
           "petscii_mono": 256}
CELLS = 1000


def frame_cells(mode: str) -> int:
    return 2000 if mode == "petscii" else 1000


def regions(mode: str) -> list[tuple[int, int, int]]:
    """(first cell, end, cells per byte) of the parts of a frame."""
    if mode == "petscii":
        return [(0, 1000, 1), (1000, 2000, 2)]
    if mode == "petscii_mono":
        return [(0, 1000, 1)]
    return [(0, 1000, unit(mode))]
MAX_TICKS = 255
BANK = 16384

S_FILL = 252                # DELTA only: a run of one value (see below)
S_BANK = 253
S_SKIP = 254
S_END = 255
SKIP_STEP = 128
MAX_S = 251
SPANS = 60                  # DELTA: the player notes at most 64 spans per frame


def unit(mode: str) -> int:
    """Cells per payload byte (PETSCII: of the characters)."""
    if mode.startswith("petscii"):
        return 1
    return 8 if mode == "bw" else 2


def _max_n(u: int) -> int:
    return {8: 248, 2: 254, 1: 255}[u]


def _join_gap(u: int) -> int:
    """Join two spans if at most this many unchanged cells lie between them."""
    return {8: 16, 2: 6, 1: 3}[u]


@dataclass
class TurboStats:
    frames: int = 0
    hold_frames: int = 0
    cells: int = 0
    spans: int = 0
    # per written frame: (ticks, spans, cells, payload bytes, PETSCII character
    # bytes, PETSCII colour spans, 0, bytes) -
    # the same shape as the ACX frame_info, for the speed check
    frame_info: list = field(default_factory=list)


def pack_cells(vals: np.ndarray, u: int) -> bytes:
    if u == 8:
        return np.packbits(vals.astype(np.uint8) & 1).tobytes()
    v = vals.astype(np.uint8)
    if u == 1:
        return v.tobytes()
    return ((v[0::2] << 4) | v[1::2]).astype(np.uint8).tobytes()


def spans_of(diff: np.ndarray, mode: str, extra_gap: int = 0) -> list[tuple[int, int, int]]:
    """(start, length, cells per byte) of the spans that cover all changed cells."""
    out = []
    for a, e, u in regions(mode):
        out += [(s, n, u) for s, n in _spans(diff[a:e], u, a, extra_gap)]
    return out


FILL_MIN = {8: 32, 2: 8, 1: 4}      # a run of one value from this length is a fill


def pieces(frame: np.ndarray, s: int, n: int, u: int, limit: int | None = None) -> list[tuple]:
    """A span split into ("lit", start, n) and ("fill", start, n, value) parts.
    limit: the end of the part of the frame - a span rounded up to whole bytes
    may reach past it (into the padding), but no piece may start there."""
    if limit is not None:
        n = min(n, limit - s)
    seg = frame[s:s + n]
    out = []
    j = 0
    lit0 = 0
    m = FILL_MIN[u]
    while j < n:
        k = j + 1
        while k < n and seg[k] == seg[j]:
            k += 1
        if k - j >= m:
            if j > lit0:
                ln = -(-(j - lit0) // u) * u
                out.append(("lit", s + lit0, ln))
                j2 = lit0 + ln                         # (rounded up into the run)
            else:
                j2 = j
            if k - j2 > 0:
                out.append(("fill", s + j2, k - j2, int(seg[j])))
            lit0 = k
        j = k
    if lit0 < n:
        out.append(("lit", s + lit0, -(-(n - lit0) // u) * u))
    return out


def _spans(diff: np.ndarray, u: int, offset: int, extra_gap: int = 0) -> list[tuple[int, int]]:
    idx = np.flatnonzero(diff) + offset
    if idx.size == 0:
        return []
    mx, gap = _max_n(u), _join_gap(u) + extra_gap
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
        out.append((a, n))
    return out


@dataclass
class Turbo:
    """Encodes frames one by one: add_frame() for every frame, then finish().
    bank: EasyFlash bank size (cells of a span never cross a bank), or None."""

    mode: str = "bw"
    bank: int | None = None
    delta: bool = False                 # DELTA: against the frame just before, with fills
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
        if a.size != frame_cells(self.mode):
            raise ValueError(f"a frame must have {frame_cells(self.mode)} cells")
        if self.mode == "petscii" and int(a[1000:].max(initial=0)) > 15:
            raise ValueError("colours must be 0..15")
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

    def _end_at(self, cell: int) -> int:
        return next(e for a, e, u in regions(self.mode) if a <= cell < e)

    def _unit_at(self, cell: int) -> int:
        return next(u for a, e, u in regions(self.mode) if a <= cell < e)

    def _byte(self, b: int) -> None:
        self._out.append(b)

    def _flush(self) -> None:
        a = self._pending
        if a is None:
            return
        out = self._out
        start_len = len(out)
        self._byte(self._ticks)
        buf = self._bufs[(self._k - 1) & 1] if self.delta else self._bufs[self._k & 1]
        n_cells = frame_cells(self.mode)
        diff = np.ones(n_cells, bool) if buf is None else a != buf
        if self.mode == "petscii" and not self.delta:
            # the colour RAM gets the colour spans: also what differs from the
            # frame just before
            last = self._bufs[(self._k - 1) & 1]
            if last is None:
                diff[1000:] = True
            else:
                diff[1000:] |= a[1000:] != last[1000:]
        spans = spans_of(diff, self.mode)
        padded = np.zeros(n_cells + 8, np.uint8)
        padded[:n_cells] = a
        if self.delta:
            parts = []
            extra = 0
            while True:
                parts = [p for sp in spans
                         for p in pieces(padded, sp[0], sp[1], sp[2], self._end_at(sp[0]))]
                if len(parts) <= SPANS or extra > 200:
                    break
                extra = extra * 2 + 4                 # too many: join more
                spans = spans_of(diff, self.mode, extra)
            spans = [(p[1], p[2], self._unit_at(p[1])) + p[3:] if p[0] == "fill"
                     else (p[1], p[2], self._unit_at(p[1])) for p in parts]
            fill_flags = [p[0] == "fill" for p in parts]
        else:
            fill_flags = [False] * len(spans)
        fills = 0
        pos = 0
        payload_bytes = 0
        cells = 0
        char_bytes = 0                                # PETSCII: one byte per cell
        col_spans = 0
        for sp, is_fill in zip(spans, fill_flags):
            s, n, u = sp[:3]
            if s < pos:                               # a rounded-up part before it
                n -= pos - s                          # already wrote these cells
                s = pos
                if not is_fill:
                    n = -(-n // u) * u
                if n <= 0:
                    continue
            skip = s - pos
            while skip > MAX_S:
                self._byte(S_SKIP)
                skip -= SKIP_STEP
            if is_fill:
                self._byte(S_FILL)
                self._byte(skip)
                self._byte(n)
                self._byte(sp[3])
                pos = s + n
                cells += n
                fills += 1
                continue
            nbytes = n // u
            if self.bank:
                here = len(out) + 2                   # where the cells start
                if here // self.bank != (here + nbytes - 1) // self.bank:
                    self._byte(S_BANK)
                    out.extend(b"\0" * (-len(out) % self.bank))
            self._byte(skip)
            self._byte(n)
            out.extend(pack_cells(padded[s:s + n], u))
            pos = s + n
            payload_bytes += nbytes
            if u == 1:
                char_bytes += nbytes
            elif self.mode == "petscii":
                col_spans += 1
            cells += n
        self._byte(S_END)
        st = self.stats
        st.frames += 1
        st.cells += cells
        st.spans += len(spans)
        st.frame_info.append((self._ticks, len(spans), cells, payload_bytes, char_bytes,
                              col_spans, fills, len(out) - start_len))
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
            extra = 2 + sum((e - a) // u + 2 * ((e - a) // _max_n(u) + 1)
                            for a, e, u in regions(self.mode))
        return len(self._out) + extra + 1

    def finish(self) -> bytes:
        if not self._finished:
            self._flush()
            self._byte(0)                             # END
            self._finished = True
        return bytes(self._out)


def crunch(frames: Iterable, mode: str = "bw", bank: int | None = None,
           delta: bool = False) -> tuple[bytes, TurboStats]:
    t = Turbo(mode=mode, bank=bank, delta=delta)
    for f in frames:
        t.add_frame(f)
    return t.finish(), t.stats


def max_frames_that_fit(frames: Iterable, limit: int, mode: str = "bw",
                        bank: int | None = None, delta: bool = False) -> int:
    t = Turbo(mode=mode, bank=bank, delta=delta)
    n = 0
    for f in frames:
        t.add_frame(f)
        if t.size_if_finished() > limit:
            return n
        n += 1
    return n


class DecodeError(ValueError):
    pass


def decode(data: bytes, mode: str = "bw", bank: int | None = None, delta: bool = False):
    """Reference decoder, does what the C64 player does.
    Returns [(frame (1000 values), ticks)] in order."""
    n_cells = frame_cells(mode)
    bufs = [np.zeros(n_cells + 24, np.int16) - 1, np.zeros(n_cells + 24, np.int16) - 1]
    out = []
    p = 0
    k = 0
    regs = regions(mode)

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
        if delta and k > 0:
            buf[:] = bufs[(k - 1) & 1]                # the replay
        pos = 0
        while True:
            s = rd()
            if s == S_END:
                break
            if s == S_FILL and delta:
                pos += rd()
                n = rd()
                v = rd()
                if pos + n > n_cells + 24:
                    raise DecodeError("fill beyond the screen")
                buf[pos:pos + n] = v
                pos += n
                continue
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
            u = next((uu for a, e, uu in regs if a <= pos < e), None)
            if u is None:
                raise DecodeError("span beyond the frame")
            if n == 0 or n % u:
                raise DecodeError("bad span length")
            nb = n // u
            if bank and p // bank != (p + nb - 1) // bank:
                raise DecodeError("span crosses a bank")
            raw = np.frombuffer(data[p:p + nb], np.uint8)
            p += nb
            if u == 8:
                vals = np.unpackbits(raw)
            elif u == 1:
                vals = raw
            else:
                vals = np.empty(nb * 2, np.uint8)
                vals[0::2] = raw >> 4
                vals[1::2] = raw & 15
            if pos + n > n_cells + 24:
                raise DecodeError("span beyond the screen")
            buf[pos:pos + n] = vals
            pos += n
        if (buf[:n_cells] < 0).any():
            raise DecodeError("cells never drawn")
        out.append((buf[:n_cells].astype(np.uint8).copy(), h))
        k += 1


def expand(decoded) -> list[bytes]:
    """One entry (1000 bytes) per animation frame, holds repeated."""
    out = []
    for frame, ticks in decoded:
        out.extend([frame.tobytes()] * ticks)
    return out
