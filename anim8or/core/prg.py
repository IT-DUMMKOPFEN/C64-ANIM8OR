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


PLAYER_FILES = {"full": "player", "quarter": "player_quarter",
                "acx_bw": "player_acx_bw", "acx_quarter": "player_acx_quarter",
                "acx_grey": "player_acx_grey", "acx_colour": "player_acx_colour",
                "acx_petscii": "player_acx_petscii",
                "acx_petscii_mono": "player_acx_petscii_mono",
                "turbo_bw": "player_turbo_bw", "turbo_quarter": "player_turbo_quarter",
                "turbo_grey": "player_turbo_grey", "turbo_colour": "player_turbo_colour",
                "turbo_petscii": "player_turbo_petscii",
                "turbo_petscii_mono": "player_turbo_petscii_mono"}
# where the data must end for each player
DATA_ENDS = {"full": DATA_START + DATA_LIMIT, "quarter": DATA_START + DATA_LIMIT,
             "acx_bw": 0xD000, "acx_quarter": 0xD000, "acx_grey": 0xC000, "acx_colour": 0xC000,
             "acx_petscii": 0xD000, "acx_petscii_mono": 0xD000,
             "turbo_bw": 0xD000, "turbo_quarter": 0xD000, "turbo_grey": 0xC000,
             "turbo_colour": 0xC000, "turbo_petscii": 0xD000, "turbo_petscii_mono": 0xD000}


FORMAT_PREFIX = {2: "turbo", 3: "delta", 4: "huff"}
for _f in ("acx", "turbo", "delta"):
    for _m in ("bw", "quarter"):
        PLAYER_FILES[f"disk_{_f}_{_m}"] = f"player_disk_{_f}_{_m}"
        DATA_ENDS[f"disk_{_f}_{_m}"] = 0xD000
_ALL_MODES = ("bw", "quarter", "grey", "colour", "petscii", "petscii_mono")
for _f in ("delta", "huff"):
    for _m in _ALL_MODES:
        PLAYER_FILES[f"{_f}_{_m}"] = f"player_{_f}_{_m}"
        DATA_ENDS[f"{_f}_{_m}"] = 0xC000 if _m in ("grey", "colour") else 0xD000


def player_key(quarter: bool = False, crunch_mode: str | None = None,
               turbo: int = 0) -> str:
    """The player for the nibble formats (crunch_mode None), an ACX mode or
    the TURBO (turbo = 2 or True), DELTA (3) or HUFF (4) format of that mode."""
    f = 2 if turbo is True else int(turbo)
    if f:
        return f"{FORMAT_PREFIX[f]}_{crunch_mode}"
    if crunch_mode is not None:
        return f"acx_{crunch_mode}"
    return "quarter" if quarter else "full"


@lru_cache(maxsize=8)
def _player_by_key(name_key: str) -> tuple[bytes, dict]:
    name = PLAYER_FILES[name_key]
    code = (RESOURCES / f"{name}.bin").read_bytes()
    meta = json.loads((RESOURCES / f"{name}.json").read_text(encoding="utf-8"))
    if LOAD_ADDRESS + len(code) != meta["data_start"]:
        raise RuntimeError(f"{name}.bin does not end at the data start address")
    return code, meta


def data_start(key: str) -> int:
    return _player_by_key(key)[1]["data_start"]


def data_limit(key: str) -> int:
    """Bytes available for the data with this player in a single .prg."""
    return DATA_ENDS[key] - data_start(key)


def _player(quarter: bool = False) -> tuple[bytes, dict]:
    return _player_by_key(player_key(quarter))


def player_code_size(quarter: bool = False, crunch_mode: str | None = None) -> int:
    """Bytes of real player code (without the zero gap up to $1000)."""
    return _player_by_key(player_key(quarter, crunch_mode))[1]["code_size"]


def apply_look(mem: bytearray, meta: dict, look: dict | None) -> None:
    """PETSCII: character set and colours into the player (see build_player)."""
    t = meta.get("look_patch")
    if not t or not look:
        return
    if look.get("lower"):
        mem[t["d018tab"]] |= 2
        mem[t["d018tab"] + 1] |= 2
    mem[t["bgcol"]] = look.get("bg", 0) & 15
    mem[t["fgcol"]] = look.get("fg", 5) & 15
    mem[t["bdcol"]] = look.get("border", look.get("bg", 0)) & 15


def build_prg(data: bytes, fps: int, quarter: bool = False, crunch_mode: str | None = None,
              end_mode: int = 0, turbo: int = 0, look: dict | None = None) -> bytes:
    """The .prg for nibble data (format v3, quarter=True: v4) or, with crunch_mode
    (bw, quarter, grey, colour), for ACX cruncher data.

    end_mode (ACX players only): 0 = endless loop, 1 = ask PLAY AGAIN? (Y/N).
    """
    key = player_key(quarter, crunch_mode, turbo)
    limit = data_limit(key)
    if len(data) > limit:
        raise ValueError(f"animation data too large: {len(data)} > {limit} bytes")
    code, meta = _player_by_key(key)
    if not meta["fps_min"] <= fps <= meta["fps_max"]:
        raise ValueError("frame rate out of range")
    mem = bytearray(code)
    for p in meta["fps_patches"]:
        if p["kind"] == "fps":
            mem[p["offset"]] = fps
        elif p["kind"] == "vsync_minus_fps":
            mem[p["offset"]] = meta["vsync_hz"] - fps
        elif p["kind"] == "endmode":
            mem[p["offset"]] = 1 if end_mode else 0
        else:  # pragma: no cover
            raise RuntimeError("unknown patch kind")
    apply_look(mem, meta, look)
    return bytes([LOAD_ADDRESS & 0xFF, LOAD_ADDRESS >> 8]) + bytes(mem) + data
