#!/usr/bin/env python3
"""Assemble the player templates with ACME and store the prebuilt players.

    python tools/build_player.py            (ACME must be in the PATH, or set ACME=...)
    python tools/build_player.py --check    only check that the stored files are up to date

There are two players: "full" (full blocks, data format v3) from
player_template.asm and "quarter" (quarter blocks, data format v4) from
player_quarter_template.asm. Writes anim8or/resources/player.bin/.json and
player_quarter.bin/.json. The frame-rate bytes are found by assembling the
template with every frame rate 3..25 and comparing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "anim8or" / "resources"
# quality -> (template, prebuilt code, description)
VARIANTS = {
    "full": ("player_template.asm", "player.bin", "player.json"),
    "quarter": ("player_quarter_template.asm", "player_quarter.bin", "player_quarter.json"),
    # the ACX cruncher players, one per mode (bw, quarter, grey, colour)
    "acx_bw": ("player_acx_template.asm", "player_acx_bw.bin", "player_acx_bw.json"),
    "acx_quarter": ("player_acx_template.asm", "player_acx_quarter.bin", "player_acx_quarter.json"),
    "acx_grey": ("player_acx_template.asm", "player_acx_grey.bin", "player_acx_grey.json"),
    "acx_colour": ("player_acx_template.asm", "player_acx_colour.bin", "player_acx_colour.json"),
}
ACX_MODES = {"acx_bw": 0, "acx_quarter": 1, "acx_grey": 2, "acx_colour": 3}
LOAD = 0x0801
DATA_START = 0x1000
VSYNC_HZ = 50
FPS_RANGE = range(3, 26)


def fill_template(fps: int, data_file: str, prg_file: str, player_file: str = "player.asm",
                  title: str = "-", version: str = "0.8a", quality: str = "full",
                  end_mode: int = 0) -> str:
    t = (RES / VARIANTS[quality][0]).read_text(encoding="utf-8")
    for k, v in {"@FPS@": str(fps), "@DATA_FILE@": data_file, "@PRG_FILE@": prg_file,
                 "@PLAYER_FILE@": player_file, "@PRG_NAME@": Path(prg_file).stem.upper(),
                 "@TITLE@": title, "@VERSION@": version,
                 "@MODE@": str(ACX_MODES.get(quality, 0)), "@ENDMODE@": str(end_mode)}.items():
        t = t.replace(k, v)
    return t


def assemble(fps: int, data: bytes, acme: str, initmem: int | None = None,
             quality: str = "full", end_mode: int = 0) -> bytes:
    """ACME output (.prg bytes) for the template with this frame rate and data."""
    with tempfile.TemporaryDirectory() as d:
        dp = Path(d)
        lines = [f"!byte {','.join(f'${b:02x}' for b in data[i:i + 20])}"
                 for i in range(0, len(data), 20)]
        (dp / "data.asm").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (dp / "player.asm").write_text(fill_template(fps, "data.asm", "out.prg", quality=quality,
                                                             end_mode=end_mode), encoding="utf-8")
        cmd = [acme] + (["--initmem", str(initmem)] if initmem is not None else []) \
            + ["-l", "symbols.txt", "player.asm"]
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ACME failed:\n{r.stdout}\n{r.stderr}")
        _last_symbols.clear()
        for line in (dp / "symbols.txt").read_text(encoding="latin-1").splitlines():
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\$([0-9a-fA-F]+)", line)
            if m:
                _last_symbols[m.group(1)] = int(m.group(2), 16)
        return (dp / "out.prg").read_bytes()


_last_symbols: dict = {}


def data_start_of(quality: str) -> int:
    """Where the animation data starts for this player (from ACME's symbol list)."""
    assemble(FPS_RANGE[0], bytes([0x80]) if quality.startswith("acx") else bytes([0xFE, 0]),
             os.environ.get("ACME", "acme"), quality=quality)
    return _last_symbols.get("anim_start", DATA_START)


def build(acme: str, quality: str = "full") -> tuple[bytes, dict]:
    acx = quality.startswith("acx")
    # data = just LOOP (nibble formats) / just END (ACX: the gamma number 1 = one 1 bit)
    loop_only = bytes([0x80]) if acx else bytes([0xFE, 0x00])
    builds = {}
    for fps in FPS_RANGE:
        builds[fps] = assemble(fps, loop_only, acme, quality=quality)
    data_start = _last_symbols.get("anim_start", DATA_START)
    for fps, prg in builds.items():
        assert prg[:2] == bytes([LOAD & 0xFF, LOAD >> 8]), "unexpected load address"
        assert len(prg) == 2 + (data_start - LOAD) + len(loop_only), "unexpected layout"
    mems = {fps: prg[2:2 + data_start - LOAD] for fps, prg in builds.items()}
    base = mems[FPS_RANGE[0]]
    diff = sorted({i for m in mems.values() for i in range(len(base)) if m[i] != base[i]})
    patches = []
    for off in diff:
        if all(m[off] == fps for fps, m in mems.items()):
            patches.append({"offset": off, "address": f"${LOAD + off:04x}", "kind": "fps"})
        elif all(m[off] == VSYNC_HZ - fps for fps, m in mems.items()):
            patches.append({"offset": off, "address": f"${LOAD + off:04x}", "kind": "vsync_minus_fps"})
        else:
            raise RuntimeError(f"byte at offset {off} depends on FPS in an unknown way")
    if acx:                                   # the END_MODE byte (0 = loop, 1 = ask)
        ask = assemble(FPS_RANGE[0], loop_only, acme, quality=quality,
                       end_mode=1)[2:2 + data_start - LOAD]
        if len(ask) != len(base):
            raise RuntimeError("END_MODE changes the size of the player")
        diff = [i for i in range(len(base)) if ask[i] != base[i]]
        if len(diff) != 1 or base[diff[0]] != 0 or ask[diff[0]] != 1:
            raise RuntimeError("END_MODE must be exactly one byte (0 / 1)")
        patches.append({"offset": diff[0], "address": f"${LOAD + diff[0]:04x}",
                        "kind": "endmode"})
    # the real end of the code: fill the unused gap with $ff instead of 0 and strip it
    marked = assemble(FPS_RANGE[0], loop_only, acme, initmem=255,
                      quality=quality)[2:2 + data_start - LOAD]
    # bytes of real code (the zero gaps, e.g. screen B in the text players, not counted)
    code_size = sum(1 for a, b in zip(marked, base) if not (a == 0xFF and b == 0))
    meta = {"comment": "generated by tools/build_player.py - do not edit",
            "quality": quality, "load_address": LOAD, "data_start": data_start, "vsync_hz": VSYNC_HZ,
            "fps_min": FPS_RANGE[0], "fps_max": FPS_RANGE[-1], "code_size": code_size,
            "fps_patches": patches}
    return base, meta


def main() -> int:
    acme = os.environ.get("ACME", "acme")
    status = 0
    for quality, (_, bin_name, json_name) in VARIANTS.items():
        base, meta = build(acme, quality)
        bin_path, json_path = RES / bin_name, RES / json_name
        js = json.dumps(meta, indent=2) + "\n"
        if "--check" in sys.argv:
            ok = (bin_path.exists() and bin_path.read_bytes() == base
                  and json_path.read_text(encoding="utf-8") == js)
            print(f"{bin_name} / {json_name} are", "up to date" if ok else "OUT OF DATE")
            status |= 0 if ok else 1
            continue
        bin_path.write_bytes(base)
        json_path.write_text(js, encoding="utf-8")
        print(f"wrote {bin_name} ({meta['code_size']} bytes of code), "
              f"{len(meta['fps_patches'])} frame-rate bytes")
    return status


if __name__ == "__main__":
    sys.exit(main())
