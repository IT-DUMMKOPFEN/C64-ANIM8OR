"""HUFF - DELTA data with a nibble Huffman code: nearly as small as ACX, fast.

The DELTA stream of a film (see turbo.py, delta=True, without bank codes)
is cut into frames. Each frame becomes a chunk:

    length (2 bytes, low first)  +  the DELTA bytes of the frame

and the bytes of all chunks are coded with one code for the whole film whose
code words are 1, 2 or 3 NIBBLES long (a Huffman code over 16 "digits"): the
most frequent k1 bytes take one nibble, the next p2 * 16 two nibbles, the
rest three. A true (bit) Huffman code is about 7 % smaller, but the 6502
needs a long time for every single bit - nibbles it reads quickly (measured:
bit by bit HUFF was slower than ACX).

The data on the C64:

    k1, p2, n         one-nibble codes, first nibbles of the two-nibble codes,
                      number of bytes in the code (0 = 256)
    n bytes           the bytes, most frequent first
    the nibble stream (high nibble first; across the EasyFlash banks)

The player decodes one chunk into a frame buffer in RAM and then draws it
with the DELTA decoder. Measured on real films: about 80-88 % of DELTA.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from . import turbo

# the frame buffer of the player: the largest frame (DELTA bytes + 2)
FBUF = {"bw": 256, "quarter": 768, "grey": 768, "colour": 768,
        "petscii": 2816, "petscii_mono": 1280}


class DecodeError(ValueError):
    pass


def nibble_code(freq: Counter) -> tuple[int, int, list[int]]:
    """(k1, p2, the bytes most frequent first) with the smallest coded size."""
    order = sorted(freq, key=lambda x: (-freq[x], x))
    n = len(order)
    cum = [0]
    for x in order:
        cum.append(cum[-1] + freq[x])
    best = None
    for k1 in range(16):
        for p2 in range(16 - k1 + 1):
            p3 = 16 - k1 - p2
            n1 = min(k1, n)
            n2 = min(k1 + p2 * 16, n)
            if n - n2 > p3 * 256 or (n > n2 and p3 == 0):
                continue
            cost = 1 * cum[n1] + 2 * (cum[n2] - cum[n1]) + 3 * (cum[n] - cum[n2])
            if best is None or cost < best[0]:
                best = (cost, k1, p2)
    return best[1], best[2], order


def _codes(k1: int, p2: int, order: list[int]) -> dict[int, list[int]]:
    """byte -> its nibbles."""
    codes = {}
    for r, x in enumerate(order):
        if r < k1:
            codes[x] = [r]
        elif r < k1 + p2 * 16:
            q = r - k1
            codes[x] = [k1 + q // 16, q % 16]
        else:
            q = r - k1 - p2 * 16
            codes[x] = [k1 + p2 + q // 256, (q // 16) % 16, q % 16]
    return codes


@dataclass
class HuffStats(turbo.TurboStats):
    delta_bytes: int = 0
    table_bytes: int = 0


def _chunks(stream: bytes, info: list) -> list[bytes]:
    out = []
    p = 0
    for fi in info:
        n = fi[7]
        out.append(bytes([n & 255, n >> 8]) + stream[p:p + n])
        p += n
    if stream[p:] != b"\0":
        raise AssertionError("DELTA stream does not end with END")
    out.append(bytes([1, 0, 0]))
    return out


def encode(stream: bytes, info: list, mode: str) -> tuple[bytes, list[int]]:
    """(HUFF data, coded nibbles per frame) from a DELTA stream without bank codes."""
    chunks = _chunks(stream, info)
    if max(len(c) for c in chunks) > FBUF[mode]:
        raise ValueError("a frame is larger than the player's frame buffer")
    k1, p2, order = nibble_code(Counter(b"".join(chunks)))
    codes = _codes(k1, p2, order)
    nib = []
    per = []
    for c in chunks:
        n0 = len(nib)
        for x in c:
            nib += codes[x]
        per.append(len(nib) - n0)
    if len(nib) & 1:
        nib.append(0)
    packed = bytes((nib[i] << 4) | nib[i + 1] for i in range(0, len(nib), 2))
    head = bytes([k1, p2, len(order) & 255]) + bytes(order)
    return head + packed, per


@dataclass
class Huff:
    """Frame by frame like the other packers: add_frame(), then finish()."""
    mode: str = "bw"
    bank: int | None = None
    stats: HuffStats = field(default_factory=HuffStats)

    def __post_init__(self):
        self._t = turbo.Turbo(mode=self.mode, bank=None, delta=True)
        self._done: bytes | None = None

    def add_frame(self, frame) -> None:
        self._t.add_frame(frame)

    def size_if_finished(self) -> int:
        # Huffman: about 70 % of DELTA (an estimate while frames are added)
        return int(self._t.size_if_finished() * 0.75) + 300

    def finish(self) -> bytes:
        if self._done is None:
            stream = self._t.finish()
            info = self._t.stats.frame_info
            data, bits = encode(stream, info, self.mode)
            st = self.stats
            ts = self._t.stats
            st.frames, st.hold_frames, st.cells, st.spans = ts.frames, ts.hold_frames, ts.cells, ts.spans
            # frame_info: the DELTA values and the coded nibbles (place 8)
            st.frame_info = [tuple(fi) + (b,) for fi, b in zip(info, bits)]
            st.delta_bytes = len(stream)
            st.table_bytes = 3 + (data[2] or 256)
            self._done = data
        return self._done


def crunch(frames: Iterable, mode: str = "bw", bank: int | None = None) -> tuple[bytes, HuffStats]:
    h = Huff(mode=mode, bank=bank)
    for f in frames:
        h.add_frame(f)
    return h.finish(), h.stats


def max_frames_that_fit(frames: Iterable, limit: int, mode: str = "bw",
                        bank: int | None = None) -> int:
    h = Huff(mode=mode, bank=bank)
    n = 0
    for f in frames:
        h.add_frame(f)
        if h.size_if_finished() > limit:
            return n
        n += 1
    return n


def unpack_stream(data: bytes, bank: int | None = None) -> bytes:
    """The DELTA stream (without bank codes) from HUFF data - what the player
    decodes chunk by chunk."""
    if len(data) < 4:
        raise DecodeError("no code table")
    k1, p2, n = data[0], data[1], data[2] or 256
    if k1 + p2 > 16:
        raise DecodeError("bad code table")
    order = data[3:3 + n]
    if len(order) != n:
        raise DecodeError("bad code table")
    body = data[3 + n:]
    nib = np.empty(len(body) * 2, np.uint8)
    b = np.frombuffer(body, np.uint8)
    nib[0::2] = b >> 4
    nib[1::2] = b & 15
    nib = nib.tolist()
    pos = 0

    def get() -> int:
        nonlocal pos
        if pos >= len(nib):
            raise DecodeError("data ends too early")
        pos += 1
        return nib[pos - 1]

    def sym() -> int:
        a = get()
        if a < k1:
            r = a
        elif a < k1 + p2:
            r = k1 + (a - k1) * 16 + get()
        else:
            r = k1 + p2 * 16 + (a - k1 - p2) * 256 + get() * 16
            r += get()
        if r >= n:
            raise DecodeError("bad code")
        return order[r]

    out = bytearray()
    while True:
        n_bytes = sym() | sym() << 8
        chunk = bytes(sym() for _ in range(n_bytes))
        out += chunk
        if chunk == b"\0":
            return bytes(out)
