"""D64 disk images (1541, 35 tracks, 170 KB) for the disk version.

The disk holds two files:

    "ANIM8OR"       the player (BASIC start, uploads the fast loader into the
                    drive, then plays)
    "ANIM8OR DATA"  the animation data, streamed by the fast loader while the
                    film plays

The data file is written track after track (1-17, then 19-35) with a sector
interleave that suits the fast loader, so the head hardly moves.
"""

from __future__ import annotations

from dataclasses import dataclass

TRACKS = 35
SECTOR = 256
DATA_PER_SECTOR = 254
DIR_TRACK = 18


def sectors_in(track: int) -> int:
    if track <= 17:
        return 21
    if track <= 24:
        return 19
    if track <= 30:
        return 18
    return 17


def offset(track: int, sector: int) -> int:
    return SECTOR * (sum(sectors_in(t) for t in range(1, track)) + sector)


IMAGE_SIZE = offset(TRACKS + 1, 0)                       # 174848
FREE_BLOCKS = sum(sectors_in(t) for t in range(1, TRACKS + 1) if t != DIR_TRACK)   # 664


class DiskFull(Exception):
    pass


def petscii_name(name: str) -> bytes:
    s = "".join(c if 32 <= ord(c) < 96 else "?" for c in name.upper())[:16]
    return s.encode("ascii").ljust(16, b"\xa0")


@dataclass
class Placed:
    name: str
    track: int
    sector: int
    blocks: int


class Disk:
    def __init__(self, title: str = "ANIM8OR", disk_id: str = "A8"):
        self.img = bytearray(IMAGE_SIZE)
        self.used = {t: set() for t in range(1, TRACKS + 1)}
        self.files: list[Placed] = []
        self.title = title
        self.disk_id = disk_id
        self.used[DIR_TRACK].update({0, 1})

    def free_blocks(self) -> int:
        return sum(sectors_in(t) - len(self.used[t]) for t in self.used if t != DIR_TRACK)

    def _alloc(self, tracks: list[int], interleave: int, start: tuple[int, int] | None):
        """Next free sector: on the same track `interleave` sectors on, else the next track."""
        if start is not None:
            t, s = start
            n = sectors_in(t)
            for k in range(n):
                c = (s + interleave + k) % n
                if c not in self.used[t]:
                    return t, c
            i = tracks.index(t) + 1
        else:
            i = 0
        for t in tracks[i:]:
            n = sectors_in(t)
            for c in range(n):
                if c not in self.used[t]:
                    return t, c
        raise DiskFull("the disk is full")

    def add_file(self, name: str, data: bytes, tracks: list[int], interleave: int) -> Placed:
        chain = []
        pos = None
        n = max(1, -(-len(data) // DATA_PER_SECTOR))
        if n > self.free_blocks():
            raise DiskFull(f"{name}: {n} blocks needed, {self.free_blocks()} free")
        for _ in range(n):
            pos = self._alloc(tracks, interleave, pos)
            self.used[pos[0]].add(pos[1])
            chain.append(pos)
        for k, (t, s) in enumerate(chain):
            part = data[k * DATA_PER_SECTOR:(k + 1) * DATA_PER_SECTOR]
            o = offset(t, s)
            if k + 1 < len(chain):
                self.img[o] = chain[k + 1][0]
                self.img[o + 1] = chain[k + 1][1]
            else:
                self.img[o] = 0
                self.img[o + 1] = len(part) + 1          # the last byte used
            self.img[o + 2:o + 2 + len(part)] = part
        p = Placed(name, chain[0][0], chain[0][1], len(chain))
        self.files.append(p)
        return p

    def finish(self) -> bytes:
        # BAM (18/0)
        o = offset(DIR_TRACK, 0)
        b = self.img
        b[o:o + 4] = bytes([DIR_TRACK, 1, 0x41, 0])
        for t in range(1, TRACKS + 1):
            n = sectors_in(t)
            free = [s for s in range(n) if s not in self.used[t]]
            bits = 0
            for s in free:
                bits |= 1 << s
            e = o + 4 * t
            b[e] = len(free)
            b[e + 1:e + 4] = bytes([bits & 255, (bits >> 8) & 255, (bits >> 16) & 255])
        b[o + 0x90:o + 0xA0] = petscii_name(self.title)
        b[o + 0xA0:o + 0xA2] = b"\xa0\xa0"
        b[o + 0xA2:o + 0xA4] = self.disk_id.upper().encode("ascii")[:2].ljust(2, b"0")
        b[o + 0xA4] = 0xA0
        b[o + 0xA5:o + 0xA7] = b"2A"
        b[o + 0xA7:o + 0xAB] = b"\xa0" * 4
        # directory (18/1): 8 entries per sector; we need only a few
        d = offset(DIR_TRACK, 1)
        b[d:d + 2] = bytes([0, 0xFF])
        for i, f in enumerate(self.files[:8]):
            e = d + 32 * i
            b[e + 2] = 0x82                                # PRG, closed
            b[e + 3] = f.track
            b[e + 4] = f.sector
            b[e + 5:e + 21] = petscii_name(f.name)
            b[e + 30] = f.blocks & 255
            b[e + 31] = f.blocks >> 8
        return bytes(b)


DATA_TRACKS = list(range(1, 18)) + list(range(19, 36))


def build(player_prg: bytes, data: bytes, title: str = "ANIM8OR",
          data_interleave: int = 8) -> tuple[bytes, Placed]:
    """The .d64 image and where the data file starts (for the player)."""
    d = Disk(title)
    # the player near the directory (track 19 and up), the data from track 1 on
    d.add_file("ANIM8OR", player_prg, list(range(19, 36)) + list(range(17, 0, -1)), 10)
    placed = d.add_file("ANIM8OR DATA", data, DATA_TRACKS, data_interleave)
    return d.finish(), placed


def capacity(player_blocks: int = 20) -> int:
    """Bytes of animation data that fit on one disk (with a player of this size)."""
    return (FREE_BLOCKS - player_blocks) * DATA_PER_SECTOR


def read_file(image: bytes, track: int, sector: int) -> bytes:
    """Follow a sector chain (for the tests)."""
    out = bytearray()
    seen = set()
    while True:
        if (track, sector) in seen:
            raise ValueError("loop in the sector chain")
        seen.add((track, sector))
        o = offset(track, sector)
        nt, ns = image[o], image[o + 1]
        if nt == 0:
            out += image[o + 2:o + ns + 1]
            return bytes(out)
        out += image[o + 2:o + 256]
        track, sector = nt, ns
