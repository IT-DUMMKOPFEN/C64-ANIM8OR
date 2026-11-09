"""The C64-ANIM8OR cruncher - data format "ACX" (Anim8or Cruncher, version 1).

A real cruncher for animations: an LZ77-type coder whose dictionary is not
only the frame being decoded but also the PREVIOUS frame - the one that is
still on the visible screen while the next frame is drawn into the hidden
one. Video frames are very similar to their predecessor, so most of a frame
becomes "copy from the previous frame", either at the same place or shifted
(motion, camera pans). All codes are variable-length bit codes (Elias gamma,
interlaced like in ZX0), and every frame is parsed optimally with dynamic
programming.

The decoder works on a frame of 1000 cells (40 x 25), each cell holding a
SYMBOL. What a symbol looks like depends on the mode (the player has the
matching table):

    mode      symbols   bits per literal   shown as
    bw          2            1             text screen: space / reversed space
    quarter    16            4             text screen: 16 quarter-block characters
    grey        5            3             bitmap mode: black, 3 greys, white
    colour     16            4             bitmap mode: the 16 C64 colours

THE BIT STREAM
--------------
Bits are read from the bytes MSB first. Numbers n >= 1 use the interlaced
Elias gamma code: for every bit of n below its top bit (from the top down)
"0" followed by that bit, then a closing "1". So 1 = "1", 2 = "001",
3 = "011", 4 = "00001" ... A number costs 2 * floor(log2 n) + 1 bits.

Every frame starts with a header number v:
    v = 1        END of the animation (then LOOP or the end-of-film prompt)
    v = 2..257   a frame follows; it stays on screen for v-1 ticks

Then come tokens until the frame has 1000 cells (p = cell position 0..999):
    0   L           PREV   copy L cells from the previous frame, same place
    10  n  s*n      LIT    n literal symbols, `bits per literal` bits each
    110 o  L        MATCH  copy L cells from this frame, starting o cells back
                           (o = 1 repeats the last cell, o = 40 the row above;
                           the copy may overlap itself)
    111 z  L        MOVE   copy L cells from the previous frame, starting at
                           p + d; z = 2d - 1 for d > 0, z = -2d for d < 0
The first frame (and so the frame after a loop) never uses PREV or MOVE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

CELLS = 1000
SCR_W = 40

MODES = ("bw", "quarter", "grey", "colour")
LIT_BITS = {"bw": 1, "quarter": 4, "grey": 3, "colour": 4}
SYMBOLS = {"bw": 2, "quarter": 16, "grey": 5, "colour": 16}

MAX_TICKS = 256                 # header v = ticks + 1 <= 257

# Shifts tried for MOVE (previous frame, other place) and offsets tried for
# MATCH (this frame, further back). Besides these fixed sets the encoder also
# finds arbitrary long MATCHes with a hash of 4 cells.
MOVE_DELTAS = tuple(sorted({dy * SCR_W + dx for dy in (-3, -2, -1, 0, 1, 2, 3)
                            for dx in (-3, -2, -1, 0, 1, 2, 3)} - {0}))
MATCH_OFFSETS = (1, 2, 3, 4, 39, 40, 41, 80, 120)
HASH_LEN = 4


def gamma_len(n: int) -> int:
    return 2 * (n.bit_length() - 1) + 1


_GAMMA = np.array([0] + [gamma_len(n) for n in range(1, CELLS + 2)], dtype=np.int64)


def zigzag(d: int) -> int:
    return 2 * d - 1 if d > 0 else -2 * d


def unzigzag(z: int) -> int:
    return (z + 1) // 2 if z & 1 else -(z // 2)


class BitWriter:
    def __init__(self):
        self.out = bytearray()
        self.acc = 0
        self.n = 0
        self.bits = 0

    def bit(self, b: int) -> None:
        self.acc = (self.acc << 1) | (b & 1)
        self.n += 1
        self.bits += 1
        if self.n == 8:
            self.out.append(self.acc)
            self.acc = 0
            self.n = 0

    def value(self, v: int, width: int) -> None:
        for i in range(width - 1, -1, -1):
            self.bit((v >> i) & 1)

    def gamma(self, n: int) -> None:
        if n < 1:
            raise ValueError("gamma code needs n >= 1")
        for i in range(n.bit_length() - 2, -1, -1):
            self.bit(0)
            self.bit((n >> i) & 1)
        self.bit(1)

    def getvalue(self) -> bytes:
        if self.n:
            return bytes(self.out) + bytes([self.acc << (8 - self.n)])
        return bytes(self.out)


def _runs(eq: np.ndarray) -> np.ndarray:
    """For every position: how many equal cells follow, starting there."""
    n = len(eq)
    ar = np.arange(n)
    pos = np.where(eq, n, ar)
    nf = np.minimum.accumulate(pos[::-1])[::-1]
    return nf - ar


@dataclass
class Token:
    kind: str           # "prev", "lit", "match", "move"
    length: int
    arg: int = 0        # offset (match) or delta (move)
    symbols: bytes = b""


# Contexts: which token came before. The prefix codes depend on it.
CTX_PREV, CTX_LIT, CTX_OTHER = 0, 1, 2
CTX_OF = {"prev": CTX_PREV, "lit": CTX_LIT, "match": CTX_OTHER, "move": CTX_OTHER}
# (bits, length) of the prefix of each token kind in each context; None = not allowed
PREFIX = {
    CTX_PREV: {"lit": (0b0, 1), "match": (0b10, 2), "move": (0b11, 2)},
    CTX_LIT: {"prev": (0b0, 1), "match": (0b10, 2), "move": (0b11, 2)},
    CTX_OTHER: {"prev": (0b0, 1), "lit": (0b10, 2), "match": (0b110, 3), "move": (0b111, 3)},
}
K_MAX = 7                       # PREV lengths: Exp-Golomb order k = 0..7 (3 header bits)


def eg_len(n: int, k: int) -> int:
    """Bits of the PREV length n >= 1 with Exp-Golomb order k."""
    return gamma_len(((n - 1) >> k) + 1) + k


def best_k(lengths: list[int]) -> int:
    if not lengths:
        return 0
    return min(range(K_MAX + 1), key=lambda k: sum(eg_len(n, k) for n in lengths))


TOP_SOURCES = 3                 # per position: the longest runs of MOVE / MATCH tried


def parse_frame(cur: np.ndarray, prev: np.ndarray | None, lit_bits: int,
                k: int = 0) -> tuple[list[Token], int]:
    """Optimal parse of one frame (PREV lengths with Exp-Golomb order k).

    Returns (tokens, bits) - bits without the frame header.
    """
    n = CELLS
    ar = np.arange(n)
    prev_run = None
    move_src = []           # (delta, token bits without the length, runs)
    match_src = []
    if prev is not None:
        prev_run = _runs(cur == prev)
        for d in MOVE_DELTAS:
            idx = ar + d
            ok = (idx >= 0) & (idx < n)
            eq = np.zeros(n, bool)
            eq[ok] = cur[ok] == prev[idx[ok]]
            r = _runs(eq)
            if r.max() >= 3:
                move_src.append((d, gamma_len(zigzag(d)), r))
    for o in MATCH_OFFSETS:
        eq = np.zeros(n, bool)
        eq[o:] = cur[o:] == cur[:-o]
        r = _runs(eq)
        if r.max() >= 2:
            match_src.append((o, gamma_len(o), r))

    def top(srcs):
        """Per position: up to TOP_SOURCES (arg, bits, run) with the longest runs."""
        if not srcs:
            return [()] * n
        R = np.stack([r for _, _, r in srcs])                  # (S, n)
        kk = min(TOP_SOURCES, len(srcs))
        order = np.argsort(-R, axis=0, kind="stable")[:kk]    # (kk, n)
        res = []
        Rl = R.T.tolist()
        ol = order.T.tolist()
        for p in range(n):
            row = Rl[p]
            res.append(tuple((srcs[i][0], srcs[i][1], row[i]) for i in ol[p] if row[i] > 0))
        return res

    move_top = top(move_src)
    match_top = top(match_src)

    # long matches at any distance: hash of HASH_LEN cells
    cb = cur.tobytes()
    extra: dict[int, tuple[int, int]] = {}
    b = cur.astype(np.int64)
    key = b[:n - HASH_LEN + 1].copy()
    for i in range(1, HASH_LEN):
        key = key * 17 + b[i:n - HASH_LEN + 1 + i]
    last: dict[int, list[int]] = {}
    fixed = set(MATCH_OFFSETS)
    for p, kv in enumerate(key.tolist()):
        cands = last.get(kv)
        if cands is None:
            last[kv] = [p]
            continue
        best_l, best_o = 0, 0
        for q in cands:
            o = p - q
            if o in fixed:
                continue
            ln = HASH_LEN
            while p + ln < n and cb[p + ln] == cb[p + ln - o]:
                ln += 1
            if ln > best_l:
                best_l, best_o = ln, o
        if best_l >= 6:
            extra[p] = (best_o, best_l)
        cands.append(p)
        if len(cands) > 4:
            del cands[0]

    G = _GAMMA.tolist()
    EG = [0] + [eg_len(m, k) for m in range(1, n + 1)]
    INF = 1 << 60
    # cost[ctx][p]: bits from p to the end when the token before p was of kind ctx
    cP = [INF] * (n + 1)
    cL = [INF] * (n + 1)
    cO = [INF] * (n + 1)
    cP[n] = cL[n] = cO[n] = 0
    chP: list = [None] * n
    chL: list = [None] * n
    chO: list = [None] * n
    litc = np.full(n + 1, INF, dtype=np.int64)        # cL as numpy
    litc[n] = 0
    lit_base = np.array([G[m] + m * lit_bits for m in range(1, n + 1)], dtype=np.int64)
    for p in range(n - 1, -1, -1):
        # best body of each kind (prefix not included), with the following context
        lim = n - p
        tot = lit_base[:lim] + litc[p + 1:p + 1 + lim]
        j = int(tot.argmin())
        b_lit = int(tot[j])
        c_lit = ("lit", 0, j + 1)
        b_prev, c_prev = INF, None
        if prev_run is not None:
            m = int(prev_run[p])
            if m > 0:
                for ln in ((m, m - 1, m - 2, 2, 1) if m > 4 else range(m, 0, -1)):
                    if 0 < ln <= m:
                        c = EG[ln] + cP[p + ln]
                        if c < b_prev:
                            b_prev, c_prev = c, ("prev", 0, ln)
        b_mat, c_mat = INF, None
        for o, tb, m in match_top[p]:
            for ln in ((m, m - 1, m - 2, 2, 1) if m > 4 else range(m, 0, -1)):
                if 0 < ln <= m:
                    c = tb + G[ln] + cO[p + ln]
                    if c < b_mat:
                        b_mat, c_mat = c, ("match", o, ln)
        e = extra.get(p)
        if e:
            o, m = e
            tb = gamma_len(o)
            for ln in (m, m - 1, m - 2):
                c = tb + G[ln] + cO[p + ln]
                if c < b_mat:
                    b_mat, c_mat = c, ("match", o, ln)
        b_mov, c_mov = INF, None
        for d, tb, m in move_top[p]:
            for ln in ((m, m - 1, m - 2, 2, 1) if m > 4 else range(m, 0, -1)):
                if 0 < ln <= m:
                    c = tb + G[ln] + cO[p + ln]
                    if c < b_mov:
                        b_mov, c_mov = c, ("move", d, ln)
        # after PREV: lit 1, match 2, move 2
        v, ch = b_lit + 1, c_lit
        if b_mat + 2 < v:
            v, ch = b_mat + 2, c_mat
        if b_mov + 2 < v:
            v, ch = b_mov + 2, c_mov
        cP[p], chP[p] = v, ch
        # after LIT: prev 1, match 2, move 2
        v, ch = b_prev + 1, c_prev
        if b_mat + 2 < v:
            v, ch = b_mat + 2, c_mat
        if b_mov + 2 < v:
            v, ch = b_mov + 2, c_mov
        cL[p], chL[p] = v, ch
        litc[p] = v
        # after MATCH / MOVE / at the frame start: prev 1, lit 2, match 3, move 3
        v, ch = b_prev + 1, c_prev
        if b_lit + 2 < v:
            v, ch = b_lit + 2, c_lit
        if b_mat + 3 < v:
            v, ch = b_mat + 3, c_mat
        if b_mov + 3 < v:
            v, ch = b_mov + 3, c_mov
        cO[p], chO[p] = v, ch
    toks = []
    p = 0
    ctx = CTX_OTHER
    tables = (chP, chL, chO)
    while p < n:
        kind, arg, ln = tables[ctx][p]
        if kind == "lit":
            toks.append(Token("lit", ln, 0, cb[p:p + ln]))
        else:
            toks.append(Token(kind, ln, arg))
        ctx = CTX_OF[kind]
        p += ln
    return toks, cO[0]


def tokens_bits(toks: list[Token], lit_bits: int, k: int) -> int:
    bits = 0
    ctx = CTX_OTHER
    for t in toks:
        bits += PREFIX[ctx][t.kind][1]
        if t.kind == "prev":
            bits += eg_len(t.length, k)
        elif t.kind == "lit":
            bits += gamma_len(t.length) + t.length * lit_bits
        elif t.kind == "match":
            bits += gamma_len(t.arg) + gamma_len(t.length)
        else:
            bits += gamma_len(zigzag(t.arg)) + gamma_len(t.length)
        ctx = CTX_OF[t.kind]
    return bits


def write_tokens(w: "BitWriter", toks: list[Token], lit_bits: int, k: int) -> None:
    ctx = CTX_OTHER
    for t in toks:
        code, width = PREFIX[ctx][t.kind]
        w.value(code, width)
        if t.kind == "prev":
            m = t.length - 1
            w.gamma((m >> k) + 1)
            w.value(m & ((1 << k) - 1), k)
        elif t.kind == "lit":
            w.gamma(t.length)
            for s in t.symbols:
                w.value(s, lit_bits)
        elif t.kind == "match":
            w.gamma(t.arg)
            w.gamma(t.length)
        else:
            w.gamma(zigzag(t.arg))
            w.gamma(t.length)
        ctx = CTX_OF[t.kind]


@dataclass
class CrunchStats:
    frames: int = 0             # frames written
    hold_frames: int = 0        # frames that only extend the time of the previous one
    tokens: dict = field(default_factory=lambda: {"prev": 0, "lit": 0, "match": 0, "move": 0})
    cells: dict = field(default_factory=lambda: {"prev": 0, "lit": 0, "match": 0, "move": 0})


@dataclass
class Cruncher:
    """Crunches frames one by one: add_frame() for every frame, then finish().

    A frame is 1000 symbols (or 25 rows of 40). A frame equal to the one
    before only makes that frame stay longer (header ticks).
    """

    mode: str = "bw"
    stats: CrunchStats = field(default_factory=CrunchStats)
    _w: BitWriter = field(default_factory=BitWriter)
    _prev: np.ndarray | None = None
    _pending: np.ndarray | None = None      # last frame, not written yet
    _ticks: int = 0
    _finished: bool = False
    _out: bytes = b""
    _pending_bits: int = 0                  # bits of the pending frame (without ticks)
    _k: int = 0                             # Exp-Golomb order used for the last frame

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode}")
        self.lit_bits = LIT_BITS[self.mode]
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
            raise RuntimeError("cruncher already finished")
        a = self._as_array(frame)
        if self._pending is not None and np.array_equal(a, self._pending) \
                and self._ticks < MAX_TICKS:
            self._ticks += 1
            self.stats.hold_frames += 1
            return
        self._flush()
        self._pending = a
        self._ticks = 1
        toks, _ = parse_frame(a, self._prev, self.lit_bits, self._k)
        k = best_k([t.length for t in toks if t.kind == "prev"])
        self._k = k
        self._pending_toks = toks
        self._pending_k = k
        self._pending_bits = 3 + tokens_bits(toks, self.lit_bits, k)

    def _flush(self) -> None:
        if self._pending is None:
            return
        self._w.gamma(self._ticks + 1)
        self._w.value(self._pending_k, 3)
        write_tokens(self._w, self._pending_toks, self.lit_bits, self._pending_k)
        st = self.stats
        st.frames += 1
        for t in self._pending_toks:
            st.tokens[t.kind] += 1
            st.cells[t.kind] += t.length
        self._prev = self._pending
        self._pending = None
        self._pending_toks = []
        self._pending_bits = 0

    def size_if_finished(self) -> int:
        bits = self._w.bits
        if self._pending is not None:
            bits += gamma_len(self._ticks + 1) + self._pending_bits
        bits += 1                                   # END
        return (bits + 7) // 8

    def finish(self) -> bytes:
        if not self._finished:
            self._flush()
            self._w.gamma(1)                        # END
            self._out = self._w.getvalue()
            self._finished = True
        return self._out


def crunch(frames: Iterable, mode: str = "bw") -> tuple[bytes, CrunchStats]:
    c = Cruncher(mode=mode)
    for f in frames:
        c.add_frame(f)
    return c.finish(), c.stats


def max_frames_that_fit(frames: Iterable, limit: int, mode: str = "bw") -> int:
    c = Cruncher(mode=mode)
    n = 0
    for f in frames:
        c.add_frame(f)
        if c.size_if_finished() > limit:
            return n
        n += 1
    return n


# ---------------------------------------------------------------------------
# reference decoder (does exactly what the C64 player does)
# ---------------------------------------------------------------------------

class DecodeError(ValueError):
    pass


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.byte = 0
        self.left = 0

    def bit(self) -> int:
        if self.left == 0:
            if self.pos >= len(self.data):
                raise DecodeError("data ends too early")
            self.byte = self.data[self.pos]
            self.pos += 1
            self.left = 8
        self.left -= 1
        return (self.byte >> self.left) & 1

    def value(self, width: int) -> int:
        v = 0
        for _ in range(width):
            v = (v << 1) | self.bit()
        return v

    def gamma(self) -> int:
        v = 1
        while self.bit() == 0:
            v = (v << 1) | self.bit()
            if v > 0xFFFF:
                raise DecodeError("number too large")
        return v


def decode(data: bytes, mode: str = "bw") -> list[tuple[bytes, int]]:
    """Returns [(frame of 1000 symbols, ticks), ...] up to END."""
    lit_bits = LIT_BITS[mode]
    r = BitReader(data)
    out = []
    prev: bytearray | None = None
    while True:
        v = r.gamma()
        if v == 1:
            return out
        ticks = v - 1
        if ticks > MAX_TICKS:
            raise DecodeError("bad frame header")
        k = r.value(3)
        cur = bytearray(CELLS)
        p = 0
        ctx = CTX_OTHER
        while p < CELLS:
            if ctx == CTX_OTHER:
                if r.bit() == 0:
                    kind = "prev"
                elif r.bit() == 0:
                    kind = "lit"
                else:
                    kind = "move" if r.bit() else "match"
            else:
                if r.bit() == 0:
                    kind = "lit" if ctx == CTX_PREV else "prev"
                else:
                    kind = "move" if r.bit() else "match"
            ctx = CTX_OF[kind]
            if kind == "lit":
                n = r.gamma()
                if p + n > CELLS:
                    raise DecodeError("literal run beyond the frame")
                for _ in range(n):
                    cur[p] = r.value(lit_bits)
                    p += 1
                continue
            if kind == "match":
                o = r.gamma()
                ln = r.gamma()
                if o > p or p + ln > CELLS:
                    raise DecodeError("bad MATCH")
                for _ in range(ln):
                    cur[p] = cur[p - o]
                    p += 1
                continue
            if kind == "prev":
                d = 0
                ln = (((r.gamma() - 1) << k) | r.value(k)) + 1
            else:
                d = unzigzag(r.gamma())
                ln = r.gamma()
            if prev is None:
                raise DecodeError("PREV/MOVE in the first frame")
            if p + ln > CELLS or p + d < 0 or p + d + ln > CELLS:
                raise DecodeError("bad PREV/MOVE")
            cur[p:p + ln] = prev[p + d:p + d + ln]
            p += ln
        out.append((bytes(cur), ticks))
        prev = cur


def expand(decoded: Sequence[tuple[bytes, int]]) -> list[bytes]:
    out = []
    for f, t in decoded:
        out += [f] * t
    return out


# ---------------------------------------------------------------------------
# frames on byte boundaries (for streams that mix frames with other records)
# ---------------------------------------------------------------------------

def crunch_frames(frames: Iterable, mode: str = "bw") -> list[tuple[bytes, int]]:
    """Crunch every frame into its own bytes: [(frame bytes, ticks), ...].

    Equal consecutive frames only make a frame stay longer (up to MAX_TICKS
    ticks). Every frame is a complete header + tokens bit stream, padded with
    0 bits to a whole byte; the player drops the rest of its bit buffer after
    a frame. The first frame never uses the previous one.
    """
    lit_bits = LIT_BITS[mode]
    top = SYMBOLS[mode] - 1
    out: list = []
    prev = None
    pending = None
    ticks = 0
    k_guess = 0

    def flush():
        nonlocal prev, k_guess
        toks, _ = parse_frame(pending, prev, lit_bits, k_guess)
        k = best_k([t.length for t in toks if t.kind == "prev"])
        k_guess = k
        w = BitWriter()
        w.gamma(ticks + 1)
        w.value(k, 3)
        write_tokens(w, toks, lit_bits, k)
        out.append((w.getvalue(), ticks))
        prev = pending

    for f in frames:
        a = np.asarray(f, dtype=np.uint8).reshape(-1)
        if a.size != CELLS or int(a.max(initial=0)) > top:
            raise ValueError("bad frame")
        if pending is not None and np.array_equal(a, pending) and ticks < MAX_TICKS:
            ticks += 1
            continue
        if pending is not None:
            flush()
        pending = a
        ticks = 1
    if pending is not None:
        flush()
    return out


def decode_frame(data: bytes, prev: bytes | None, mode: str) -> tuple[bytes, int, int]:
    """Decode one byte-aligned frame. Returns (frame, ticks, bytes used)."""
    r = BitReader(data)
    v = r.gamma()
    if v < 2:
        raise DecodeError("not a frame")
    ticks = v - 1
    k = r.value(3)
    lit_bits = LIT_BITS[mode]
    cur = bytearray(CELLS)
    p = 0
    ctx = CTX_OTHER
    while p < CELLS:
        if ctx == CTX_OTHER:
            if r.bit() == 0:
                kind = "prev"
            elif r.bit() == 0:
                kind = "lit"
            else:
                kind = "move" if r.bit() else "match"
        else:
            if r.bit() == 0:
                kind = "lit" if ctx == CTX_PREV else "prev"
            else:
                kind = "move" if r.bit() else "match"
        ctx = CTX_OF[kind]
        if kind == "lit":
            n = r.gamma()
            if p + n > CELLS:
                raise DecodeError("literal run beyond the frame")
            for _ in range(n):
                cur[p] = r.value(lit_bits)
                p += 1
            continue
        if kind == "match":
            o = r.gamma()
            ln = r.gamma()
            if o > p or p + ln > CELLS:
                raise DecodeError("bad MATCH")
            for _ in range(ln):
                cur[p] = cur[p - o]
                p += 1
            continue
        if kind == "prev":
            d = 0
            ln = (((r.gamma() - 1) << k) | r.value(k)) + 1
        else:
            d = unzigzag(r.gamma())
            ln = r.gamma()
        if prev is None or p + ln > CELLS or p + d < 0 or p + d + ln > CELLS:
            raise DecodeError("bad PREV/MOVE")
        cur[p:p + ln] = prev[p + d:p + d + ln]
        p += ln
    return bytes(cur), ticks, r.pos
