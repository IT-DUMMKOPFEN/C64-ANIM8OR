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
Bits are read from the bytes MSB first. Whole bytes (4-bit literals) are
taken from the stream where the reader stands, between the bit-buffer bytes
(like ZX0): the bit reader loads its next byte only when it needs a bit. Numbers n >= 1 use the interlaced
Elias gamma code: for every bit of n below its top bit (from the top down)
"0" followed by that bit, then a closing "1". So 1 = "1", 2 = "001",
3 = "011", 4 = "00001" ... A number costs 2 * floor(log2 n) + 1 bits.

Every frame starts with a header number v:
    v = 1        END of the animation (then LOOP or the end-of-film prompt)
    v = 2..257   a frame follows; it stays on screen for v-1 ticks

Then come tokens until the frame has 1000 cells (p = cell position 0..999):
    0   L           PREV   copy L cells from the previous frame, same place
    10  n  s*n      LIT    n literal symbols: 1 bit (bw) or 3 bits (grey) each
                           in the bit stream; 4-bit symbols (quarter, colour)
                           as whole BYTES, two per byte, high nibble first
                           (an odd run leaves the last low nibble unused)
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

MODES = ("bw", "quarter", "grey", "colour", "petscii", "petscii_mono")
LIT_BITS = {"bw": 1, "quarter": 4, "grey": 3, "colour": 4, "petscii": 8, "petscii_mono": 8}
SYMBOLS = {"bw": 2, "quarter": 16, "grey": 5, "colour": 16, "petscii": 256,
           "petscii_mono": 256}


def planes(mode: str) -> list[tuple[int, int, int]]:
    """(first cell, end, literal bits) of the parts of a frame. PETSCII frames have
    2000 cells: 1000 characters (8-bit literals) and 1000 colours (4-bit)."""
    if mode == "petscii":
        return [(0, 1000, 8), (1000, 2000, 4)]
    return [(0, 1000, LIT_BITS[mode])]


def frame_cells(mode: str) -> int:
    return planes(mode)[-1][1]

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


_GAMMA = np.array([0] + [gamma_len(n) for n in range(1, 2 * CELLS + 2)], dtype=np.int64)


def zigzag(d: int) -> int:
    return 2 * d - 1 if d > 0 else -2 * d


def unzigzag(z: int) -> int:
    return (z + 1) // 2 if z & 1 else -(z // 2)


class BitWriter:
    """Bits MSB first, and whole bytes in between (read by the C64 as bytes).

    A byte for bits is reserved in the output when the first of its bits is
    written - exactly when the C64's bit reader would load it.
    """

    def __init__(self):
        self.out = bytearray()
        self.cur = -1
        self.left = 0
        self.bits = 0

    def bit(self, b: int) -> None:
        if self.left == 0:
            self.out.append(0)
            self.cur = len(self.out) - 1
            self.left = 8
        self.left -= 1
        if b & 1:
            self.out[self.cur] |= 1 << self.left
        self.bits += 1

    def value(self, v: int, width: int) -> None:
        for i in range(width - 1, -1, -1):
            self.bit((v >> i) & 1)

    def byte(self, v: int) -> None:
        self.out.append(v & 0xFF)
        self.bits += 8

    def gamma(self, n: int) -> None:
        if n < 1:
            raise ValueError("gamma code needs n >= 1")
        for i in range(n.bit_length() - 2, -1, -1):
            self.bit(0)
            self.bit((n >> i) & 1)
        self.bit(1)

    def getvalue(self) -> bytes:
        return bytes(self.out)


def lit_cost(n: int, lit_bits: int) -> int:
    """Bits of n literal symbols (4 bits: packed bytes, 8 bits: bytes)."""
    if lit_bits == 4:
        return 8 * ((n + 1) // 2)
    return n * lit_bits


def write_literals(w: BitWriter, symbols: bytes, lit_bits: int) -> None:
    if lit_bits == 8:
        for x in symbols:
            w.byte(x)
        return
    if lit_bits == 4:
        for i in range(0, len(symbols), 2):
            hi = symbols[i]
            lo = symbols[i + 1] if i + 1 < len(symbols) else 0
            w.byte((hi << 4) | lo)
    else:
        for x in symbols:
            w.value(x, lit_bits)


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


def _borders(lit_bits) -> set:
    """Where one literal plane ends and the next starts (PETSCII: 1000)."""
    if isinstance(lit_bits, list):
        return {e for _, e, _ in lit_bits[:-1]}
    return set()


def ctx_after(kind: str, end: int, borders: set) -> int:
    """The context after a token. A literal run that ends at a plane border
    is followed by the context of the frame start (any token may follow)."""
    if kind == "lit" and end in borders:
        return CTX_OTHER
    return CTX_OF[kind]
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


def parse_frame(cur: np.ndarray, prev: np.ndarray | None, lit_bits,
                k: int = 0) -> tuple[list[Token], int]:
    """Optimal parse of one frame (PREV lengths with Exp-Golomb order k).

    lit_bits: bits per literal, or a list of planes (first, end, bits) - a
    literal run never crosses a plane border. Returns (tokens, bits) - bits
    without the frame header.
    """
    n = len(cur)
    pl = lit_bits if isinstance(lit_bits, list) else [(0, n, lit_bits)]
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
        key = key * 257 + b[i:n - HASH_LEN + 1 + i]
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
            if cb[p:p + HASH_LEN] != cb[q:q + HASH_LEN]:
                continue                                  # (hash collision)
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
    lit_bases = {b: np.array([G[m] + lit_cost(m, b) for m in range(1, n + 1)], dtype=np.int64)
                 for _, _, b in pl}
    plane_of = np.zeros(n, np.int64)
    for i, (a, e, b) in enumerate(pl):
        plane_of[a:e] = i
    plane_of = plane_of.tolist()
    for p in range(n - 1, -1, -1):
        # best body of each kind (prefix not included), with the following context
        a, e, b = pl[plane_of[p]]
        lim = e - p
        tot = lit_bases[b][:lim] + litc[p + 1:p + 1 + lim]
        if e < n:                                     # a run up to the plane border
            tot[lim - 1] = lit_bases[b][lim - 1] + min(cO[e], INF)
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
    borders = {e for _, e, _ in pl[:-1]}
    while p < n:
        kind, arg, ln = tables[ctx][p]
        if kind == "lit":
            toks.append(Token("lit", ln, 0, cb[p:p + ln]))
        else:
            toks.append(Token(kind, ln, arg))
        ctx = ctx_after(kind, p + ln, borders)
        p += ln
    return toks, cO[0]


def _bits_at(lit_bits, p: int) -> int:
    if isinstance(lit_bits, list):
        for a, e, b in lit_bits:
            if a <= p < e:
                return b
    return lit_bits


def tokens_bits(toks: list[Token], lit_bits, k: int) -> int:
    bits = 0
    borders = _borders(lit_bits)
    ctx = CTX_OTHER
    p = 0
    for t in toks:
        bits += PREFIX[ctx][t.kind][1]
        if t.kind == "prev":
            bits += eg_len(t.length, k)
        elif t.kind == "lit":
            bits += gamma_len(t.length) + lit_cost(t.length, _bits_at(lit_bits, p))
        elif t.kind == "match":
            bits += gamma_len(t.arg) + gamma_len(t.length)
        else:
            bits += gamma_len(zigzag(t.arg)) + gamma_len(t.length)
        ctx = ctx_after(t.kind, p + t.length, borders)
        p += t.length
    return bits


def write_tokens(w: "BitWriter", toks: list[Token], lit_bits, k: int) -> None:
    borders = _borders(lit_bits)
    ctx = CTX_OTHER
    p = 0
    for t in toks:
        code, width = PREFIX[ctx][t.kind]
        w.value(code, width)
        if t.kind == "prev":
            m = t.length - 1
            w.gamma((m >> k) + 1)
            w.value(m & ((1 << k) - 1), k)
        elif t.kind == "lit":
            w.gamma(t.length)
            write_literals(w, t.symbols, _bits_at(lit_bits, p))
        elif t.kind == "match":
            w.gamma(t.arg)
            w.gamma(t.length)
        else:
            w.gamma(zigzag(t.arg))
            w.gamma(t.length)
        ctx = ctx_after(t.kind, p + t.length, borders)
        p += t.length


@dataclass
class CrunchStats:
    frames: int = 0             # frames written
    hold_frames: int = 0        # frames that only extend the time of the previous one
    tokens: dict = field(default_factory=lambda: {"prev": 0, "lit": 0, "match": 0, "move": 0})
    cells: dict = field(default_factory=lambda: {"prev": 0, "lit": 0, "match": 0, "move": 0})
    # per written frame: (ticks, PREV tokens, LIT tokens, MATCH tokens, MOVE tokens,
    # literal cells, copied cells (MATCH + MOVE), bits) - for the speed check
    frame_info: list = field(default_factory=list)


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
        self.lit_bits = planes(self.mode) if self.mode == "petscii" else LIT_BITS[self.mode]
        self.top = SYMBOLS[self.mode] - 1
        self.cells = frame_cells(self.mode)

    def _as_array(self, frame) -> np.ndarray:
        if isinstance(frame, np.ndarray):
            a = frame.astype(np.uint8).reshape(-1)
        else:
            a = np.frombuffer(b"".join(bytes(r) for r in frame), dtype=np.uint8)
        if a.size != self.cells:
            raise ValueError(f"a frame must have {self.cells} cells")
        if int(a.max(initial=0)) > self.top:
            raise ValueError(f"cell values must be 0..{self.top}")
        if self.mode == "petscii" and int(a[1000:].max(initial=0)) > 15:
            raise ValueError("colours must be 0..15")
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
        n = {"prev": 0, "lit": 0, "match": 0, "move": 0}
        c = dict(n)
        for t in self._pending_toks:
            st.tokens[t.kind] += 1
            st.cells[t.kind] += t.length
            n[t.kind] += 1
            c[t.kind] += t.length
        st.frame_info.append((self._ticks, n["prev"], n["lit"], n["match"], n["move"],
                              c["lit"], c["match"] + c["move"], self._pending_bits))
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
        self.cur = 0
        self.left = 0

    def bit(self) -> int:
        if self.left == 0:
            if self.pos >= len(self.data):
                raise DecodeError("data ends too early")
            self.cur = self.data[self.pos]
            self.pos += 1
            self.left = 8
        self.left -= 1
        return (self.cur >> self.left) & 1

    def value(self, width: int) -> int:
        v = 0
        for _ in range(width):
            v = (v << 1) | self.bit()
        return v

    def byte(self) -> int:
        if self.pos >= len(self.data):
            raise DecodeError("data ends too early")
        b = self.data[self.pos]
        self.pos += 1
        return b

    def literals(self, n: int, lit_bits: int) -> list:
        if lit_bits == 8:
            return [self.byte() for _ in range(n)]
        if lit_bits == 4:
            out = []
            while len(out) < n:
                b = self.byte()
                out.append(b >> 4)
                if len(out) < n:
                    out.append(b & 15)
            return out
        return [self.value(lit_bits) for _ in range(n)]

    def gamma(self) -> int:
        v = 1
        while self.bit() == 0:
            v = (v << 1) | self.bit()
            if v > 0xFFFF:
                raise DecodeError("number too large")
        return v


def decode(data: bytes, mode: str = "bw") -> list[tuple[bytes, int]]:
    """Returns [(frame of 1000 symbols (PETSCII: 2000), ticks), ...] up to END."""
    pl = planes(mode)
    CELLS = frame_cells(mode)
    borders = {e for _, e, _ in pl[:-1]}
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
                if p + n in borders:
                    ctx = CTX_OTHER
                if p + n > CELLS:
                    raise DecodeError("literal run beyond the frame")
                bits = next(b for a, e, b in pl if a <= p < e)
                if not any(a <= p and p + n <= e for a, e, _ in pl):
                    raise DecodeError("literal run crosses a plane")
                for x in r.literals(n, bits):
                    cur[p] = x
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
