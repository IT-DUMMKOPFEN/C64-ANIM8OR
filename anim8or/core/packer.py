"""The C64-ANIM8OR nibble packer - data format version 3 and version 4.

An in-house development by IT-Dummkopfen. The complete format description is
in the in-app help; in short:

Version 3 ("full blocks"): every cell is black or white.
Version 4 ("quarter blocks"): every cell shows one of 16 characters made of
2 x 2 quarter blocks, so the picture has 80 x 50 points. Only the coding of
the rows differs (see row_nibbles_quarter); the commands are the same.

Version 3 in detail:

The data is a stream of 4-bit nibbles, two per byte, high nibble first.
Every text row (40 cells) is stored as run lengths; colours are not stored
because they alternate, and every row starts with a BLACK run (length 0 if
the row starts white).

  start of a row:
    0..D      first run (black), length 0..13
    E,a       first run (black), length 14+a     (14..29)
    F,0..A    first run (black), length 30..40
    F,B,n     SAME    n+1 rows (1..16) as in the previous frame
    F,C,h,l   COPY    row h*16+l (0..24) of the previous frame
    F,D,n     REPEAT  the row above, n+1 times (1..16)
    F,E,h,l   HOLD    show the previous frame x = h*16+l more ticks (1..255)
    F,E,0,0   LOOP    end of the data, start again with the first frame
    F,F       END     end of the frame
  further runs of a row (the colour toggles each time):
    0..D      length 1..14   (value + 1)
    E,a       length 15+a    (15..30)
    F,a       length 31+a    (31..40)

For every frame the cheapest combination of runs and commands is found with
dynamic programming over the 25 rows. Identical consecutive frames become
HOLD commands.

Version 4: a cell value is a symbol 0..15, one bit per quarter
(1 = upper left, 2 = upper right, 4 = lower left, 8 = lower right;
0 = empty, 15 = full). A row is
    first run of EMPTY cells, coded exactly like the first run of version 3
    (0..D / E,a / F,0..A; F,B..F are the commands), then items until the
    row has 40 cells:
      0,len     run of EMPTY cells
      F,len     run of FULL cells
      1..E      one cell with this quarter-block symbol
    len:  0..D = 1..14,  E,a = 15+a (15..30),  F,a = 31+a (31..40)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

SCR_W = 40
SCR_H = 25

CMD_SAME = 0xB
CMD_COPY = 0xC
CMD_REP = 0xD
CMD_HOLD = 0xE
CMD_END = 0xF

MAX_ROWS_PER_CMD = 16      # SAME / REPEAT: n+1 must fit into one nibble
MAX_HOLD = 255             # HOLD: x must fit into two nibbles (0 = LOOP)

# Memory available for animation data in the player: $1000-$CFFF
DATA_START = 0x1000
DATA_END = 0xD000
DATA_LIMIT = DATA_END - DATA_START          # 49152 bytes

# Version 4: the screen code of every quarter-block symbol 0..15
# (bit 0 = upper left, bit 1 = upper right, bit 2 = lower left, bit 3 = lower right).
QUARTER_SCREEN_CODES = (
    0x60,  # 0   empty        (96)
    0x7E,  # 1   upper left   (126)
    0x7C,  # 2   upper right  (124)
    0xE2,  # 3   upper half   (226)
    0x7B,  # 4   lower left   (123)
    0x61,  # 5   left half    (97)
    0xFF,  # 6   upper right + lower left (255)
    0xEC,  # 7   all but lower right      (236)
    0x6C,  # 8   lower right  (108)
    0x7F,  # 9   upper left + lower right (127)
    0xE1,  # 10  right half   (225)
    0xFB,  # 11  all but lower left       (251)
    0x62,  # 12  lower half   (98)
    0xFC,  # 13  all but upper right      (252)
    0xFE,  # 14  all but upper left       (254)
    0xA0,  # 15  full         (160)
)
SYM_EMPTY = 0
SYM_FULL = 15

# A row is a bytes object of 40 values: 0 = black, 1 = white (version 3) or
# a quarter-block symbol 0..15 (version 4).
Row = bytes
Frame = Sequence[Row]       # 25 rows


def row_runs(row: Row) -> list[int]:
    """Run lengths of a row. The first run is black and may be 0."""
    runs = []
    colour = 0
    x = 0
    while x < SCR_W:
        n = 0
        while x < SCR_W and row[x] == colour:
            n += 1
            x += 1
        runs.append(n)
        colour ^= 1
    return runs


def row_nibbles(row: Row) -> list[int]:
    """The nibbles that store one row as runs."""
    runs = row_runs(row)
    out = []
    first = runs[0]
    if first <= 13:
        out.append(first)
    elif first <= 29:
        out += [0xE, first - 14]
    else:
        out += [0xF, first - 30]
    for n in runs[1:]:
        if n <= 14:
            out.append(n - 1)
        elif n <= 30:
            out += [0xE, n - 15]
        else:
            out += [0xF, n - 31]
    return out


def _first_run(n: int) -> list[int]:
    """Version 3 and 4: the first run of a row (0..40 cells)."""
    if n <= 13:
        return [n]
    if n <= 29:
        return [0xE, n - 14]
    return [0xF, n - 30]


def _run_length(n: int) -> list[int]:
    """Version 3 (further runs) and version 4 (run length after 0 or F): 1..40."""
    if n <= 14:
        return [n - 1]
    if n <= 30:
        return [0xE, n - 15]
    return [0xF, n - 31]


def row_nibbles_quarter(row: Row) -> list[int]:
    """Version 4: the nibbles of one row of quarter-block symbols."""
    x = 0
    while x < SCR_W and row[x] == SYM_EMPTY:
        x += 1
    out = _first_run(x)
    while x < SCR_W:
        s = row[x]
        if s == SYM_EMPTY or s == SYM_FULL:
            n = 0
            while x < SCR_W and row[x] == s:
                n += 1
                x += 1
            out.append(s)
            out += _run_length(n)
        else:
            out.append(s)
            x += 1
    return out


@dataclass
class PackStats:
    frames: int = 0                 # frames written (without HOLD repeats)
    hold_frames: int = 0            # frames replaced by HOLD
    hold_cmds: int = 0
    rle_rows: int = 0
    rep_rows: int = 0
    rep_cmds: int = 0
    same_rows: int = 0
    same_cmds: int = 0
    copy_rows: int = 0


@dataclass
class Packer:
    """Packs frames one by one. Call add_frame() for every frame, then finish().

    quarter=False: format version 3 (cells 0/1); quarter=True: version 4
    (cells are quarter-block symbols 0..15).
    """

    quarter: bool = False
    nibbles: bytearray = field(default_factory=bytearray)
    stats: PackStats = field(default_factory=PackStats)
    _prev: tuple | None = None
    _pending_hold: int = 0
    _row_cache: dict = field(default_factory=dict)
    _finished: bool = False

    # ---- public API ----------------------------------------------------------

    def add_frame(self, frame: Frame) -> None:
        if self._finished:
            raise RuntimeError("packer already finished")
        cur = tuple(bytes(r) for r in frame)
        if len(cur) != SCR_H or any(len(r) != SCR_W for r in cur):
            raise ValueError("a frame must have 25 rows of 40 cells")
        top = SYM_FULL if self.quarter else 1
        if any(max(r) > top for r in cur):
            raise ValueError(f"cell values must be 0..{top}")
        if self._prev is not None and cur == self._prev:
            self._pending_hold += 1
            self.stats.hold_frames += 1
            if self._pending_hold == MAX_HOLD:
                self._put_hold(MAX_HOLD)
                self._pending_hold = 0
            return
        if self._pending_hold:
            self._put_hold(self._pending_hold)
            self._pending_hold = 0
        self._put_frame(cur, self._prev)
        self._prev = cur

    def size_if_finished(self) -> int:
        """Data size in bytes if finish() were called now."""
        n = len(self.nibbles) + (4 if self._pending_hold else 0) + 4
        return (n + 1) // 2

    def finish(self) -> bytes:
        """Write the remaining HOLD, LOOP and padding; return the packed bytes."""
        if not self._finished:
            if self._pending_hold:
                self._put_hold(self._pending_hold)
                self._pending_hold = 0
            self._put_hold(0)                    # LOOP
            if len(self.nibbles) & 1:
                self.nibbles.append(0)           # pad to a whole byte
            self._finished = True
        nb = self.nibbles
        return bytes((nb[i] << 4) | nb[i + 1] for i in range(0, len(nb), 2))

    # ---- internals -----------------------------------------------------------

    def _put_hold(self, x: int) -> None:
        self.nibbles += bytes((0xF, CMD_HOLD, x >> 4, x & 15))
        if x:
            self.stats.hold_cmds += 1

    def _rle(self, row: Row) -> list[int]:
        nib = self._row_cache.get(row)
        if nib is None:
            nib = row_nibbles_quarter(row) if self.quarter else row_nibbles(row)
            self._row_cache[row] = nib
        return nib

    def _put_frame(self, cur: tuple, prev: tuple | None) -> None:
        H = SCR_H
        fe_len = [0] * H
        fb_len = [0] * H
        fc_row = [-1] * H
        prev_index = {}
        if prev is not None:
            for r in range(H - 1, -1, -1):          # first occurrence wins
                prev_index[prev[r]] = r
        for y in range(H):
            if y > 0:
                k = 0
                above = cur[y - 1]
                while y + k < H and cur[y + k] == above:
                    k += 1
                fe_len[y] = min(k, MAX_ROWS_PER_CMD)
            if prev is not None:
                k = 0
                while y + k < H and cur[y + k] == prev[y + k]:
                    k += 1
                fb_len[y] = min(k, MAX_ROWS_PER_CMD)
                fc_row[y] = prev_index.get(cur[y], -1)

        best = [0] * (H + 1)
        how = [0] * H
        arg = [1] * H
        for y in range(H - 1, -1, -1):
            # preference on equal cost: runs, REPEAT, SAME, COPY
            b = len(self._rle(cur[y])) + best[y + 1]
            h, a = 0, 1
            for n in range(1, fe_len[y] + 1):
                c = 3 + best[y + n]
                if c < b:
                    b, h, a = c, CMD_REP, n
            for n in range(1, fb_len[y] + 1):
                c = 3 + best[y + n]
                if c < b:
                    b, h, a = c, CMD_SAME, n
            if fc_row[y] >= 0:
                c = 4 + best[y + 1]
                if c < b:
                    b, h, a = c, CMD_COPY, fc_row[y]
            best[y], how[y], arg[y] = b, h, a

        out = self.nibbles
        st = self.stats
        y = 0
        while y < H:
            h, a = how[y], arg[y]
            if h == 0:
                out += bytes(self._rle(cur[y]))
                st.rle_rows += 1
                y += 1
            elif h == CMD_REP:
                out += bytes((0xF, CMD_REP, a - 1))
                st.rep_rows += a
                st.rep_cmds += 1
                y += a
            elif h == CMD_SAME:
                out += bytes((0xF, CMD_SAME, a - 1))
                st.same_rows += a
                st.same_cmds += 1
                y += a
            else:
                out += bytes((0xF, CMD_COPY, a >> 4, a & 15))
                st.copy_rows += 1
                y += 1
        out += bytes((0xF, CMD_END))
        st.frames += 1


def pack(frames: Iterable[Frame], quarter: bool = False) -> tuple[bytes, PackStats]:
    """Pack a whole animation. Returns (data bytes, statistics)."""
    p = Packer(quarter=quarter)
    for f in frames:
        p.add_frame(f)
    data = p.finish()
    return data, p.stats


def max_frames_that_fit(frames: Iterable[Frame], limit: int = DATA_LIMIT,
                        quarter: bool = False) -> int:
    """How many frames from the start of the sequence fit into `limit` bytes."""
    p = Packer(quarter=quarter)
    n = 0
    for f in frames:
        p.add_frame(f)
        if p.size_if_finished() > limit:
            return n
        n += 1
    return n


def data_to_asm(data: bytes, per_line: int = 20) -> str:
    """ACME source: '!byte $xx,...' lines, at most `per_line` values, no trailing comma."""
    lines = []
    for i in range(0, len(data), per_line):
        chunk = data[i:i + per_line]
        lines.append("!byte " + ",".join(f"${b:02x}" for b in chunk))
    return "\n".join(lines) + "\n"
