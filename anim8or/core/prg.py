"""Builds the C64 program file (.prg) without an assembler.

There are two players: one for full blocks (data format v3, from
resources/player_template.asm) and one for quarter blocks (format v4, from
resources/player_quarter_template.asm). Each is assembled once with ACME
(tools/build_player.py). The result is stored as

    resources/player.bin    memory $0801-$0FFF: BASIC line, player code,
                            tables, zero bytes up to $1000
    resources/player.json   where the frame-rate bytes are in player.bin
    (player_quarter.bin / player_quarter.json for quarter blocks)

A .prg is then simply:  load address $0801 + player.bin (with the frame rate
patched in) + the packed animation data at $1000. The tests check that this is
byte-for-byte what ACME produces from the exported .asm files.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .packer import DATA_LIMIT, DATA_START

RESOURCES = Path(__file__).resolve().parent.parent / "resources"
LOAD_ADDRESS = 0x0801


PLAYER_FILES = {"full": "player", "quarter": "player_quarter"}


@lru_cache(maxsize=2)
def _player(quarter: bool = False) -> tuple[bytes, dict]:
    name = PLAYER_FILES["quarter" if quarter else "full"]
    code = (RESOURCES / f"{name}.bin").read_bytes()
    meta = json.loads((RESOURCES / f"{name}.json").read_text(encoding="utf-8"))
    if LOAD_ADDRESS + len(code) != DATA_START:
        raise RuntimeError("player.bin does not end at the data start address")
    return code, meta


def player_code_size(quarter: bool = False) -> int:
    """Bytes of real player code (without the zero gap up to $1000)."""
    return _player(quarter)[1]["code_size"]


def build_prg(data: bytes, fps: int, quarter: bool = False) -> bytes:
    """The .prg for data of format v3 (quarter=False) or v4 (quarter=True)."""
    if len(data) > DATA_LIMIT:
        raise ValueError(f"animation data too large: {len(data)} > {DATA_LIMIT} bytes")
    code, meta = _player(quarter)
    if not meta["fps_min"] <= fps <= meta["fps_max"]:
        raise ValueError("frame rate out of range")
    mem = bytearray(code)
    for p in meta["fps_patches"]:
        if p["kind"] == "fps":
            mem[p["offset"]] = fps
        elif p["kind"] == "vsync_minus_fps":
            mem[p["offset"]] = meta["vsync_hz"] - fps
        else:  # pragma: no cover
            raise RuntimeError("unknown patch kind")
    return bytes([LOAD_ADDRESS & 0xFF, LOAD_ADDRESS >> 8]) + bytes(mem) + data
