"""The C64-ANIM8OR nibble packer - data format version 3.

An in-house development by IT-Dummkopfen. The complete format description is
in the in-app help (and docs/HELP.md); in short:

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

# A row is a bytes object of 40 values, 0 = black, 1 = white.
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
    """Packs frames one by one. Call add_frame() for every frame, then finish()."""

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
            nib = row_nibbles(row)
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


def pack(frames: Iterable[Frame]) -> tuple[bytes, PackStats]:
    """Pack a whole animation. Returns (data bytes, statistics)."""
    p = Packer()
    for f in frames:
        p.add_frame(f)
    data = p.finish()
    return data, p.stats


def max_frames_that_fit(frames: Iterable[Frame], limit: int = DATA_LIMIT) -> int:
    """How many frames from the start of the sequence fit into `limit` bytes."""
    p = Packer()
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
