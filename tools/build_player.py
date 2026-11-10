#!/usr/bin/env python3
"""Assemble the player templates with ACME and store the prebuilt players.

    python tools/build_player.py            (ACME must be in the PATH, or set ACME=...)
    python tools/build_player.py --check    only check that the stored files are up to date

Program players (.prg), memory $0801 up to the start of the data:
    full / quarter          nibble packer (formats v3 / v4)
    acx_bw ... acx_colour   ACX cruncher, one per mode
EasyFlash players (.crt), bank 0 of the cartridge (ROML = player, ROMH = start code):
    ef_bw ... ef_colour     ACX cruncher, without sound
    efs_bw ... efs_colour   ACX cruncher, with sound

The bytes that depend on the frame rate are found by assembling every frame
rate 3..25 and comparing; END_MODE likewise (0 / 1). The sound timer bytes
come from ACME's symbol list.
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
LOAD = 0x0801
DATA_START = 0x1000
VSYNC_HZ = 50
FPS_RANGE = range(3, 26)
DEFAULT_TIMER = 123                       # 8 kHz (patched by the app)
MODES = {"bw": 0, "quarter": 1, "grey": 2, "colour": 3, "petscii": 4, "petscii_mono": 5}

# name -> (template, target 0 = prg / 1 = easyflash, sound, mode or None[, format])
VARIANTS: dict[str, tuple] = {
    "full": ("player_template.asm", 0, 0, None),
    "quarter": ("player_quarter_template.asm", 0, 0, None),
}
for _m in MODES:
    VARIANTS[f"acx_{_m}"] = ("player_acx_template.asm", 0, 0, _m)
for _m in MODES:
    VARIANTS[f"ef_{_m}"] = ("player_acx_template.asm", 1, 0, _m)
for _m in MODES:
    VARIANTS[f"efs_{_m}"] = ("player_acx_template.asm", 1, 1, _m)
# EasyFlash with the nibble packer's data (black/white v3, quarter blocks v4)
for _m in ("bw", "quarter"):
    VARIANTS[f"efn_{_m}"] = ("player_acx_template.asm", 1, 0, _m, 1)
    VARIANTS[f"efns_{_m}"] = ("player_acx_template.asm", 1, 1, _m, 1)
# TURBO (fast byte format): program, EasyFlash, EasyFlash with sound
for _m in ("bw", "quarter", "grey", "colour", "petscii", "petscii_mono"):
    VARIANTS[f"turbo_{_m}"] = ("player_acx_template.asm", 0, 0, _m, 2)
    VARIANTS[f"eft_{_m}"] = ("player_acx_template.asm", 1, 0, _m, 2)
    VARIANTS[f"efts_{_m}"] = ("player_acx_template.asm", 1, 1, _m, 2)
# The disk version (D64): ACX, TURBO, DELTA - black/white and quarter blocks
for _m in ("bw", "quarter"):
    VARIANTS[f"disk_acx_{_m}"] = ("player_acx_template.asm", 2, 0, _m, 0)
    VARIANTS[f"disk_turbo_{_m}"] = ("player_acx_template.asm", 2, 0, _m, 2)
    VARIANTS[f"disk_delta_{_m}"] = ("player_acx_template.asm", 2, 0, _m, 3)
# DELTA (TURBO against the last frame, with fills)
for _m in ("bw", "quarter", "grey", "colour", "petscii", "petscii_mono"):
    VARIANTS[f"delta_{_m}"] = ("player_acx_template.asm", 0, 0, _m, 3)
    VARIANTS[f"efd_{_m}"] = ("player_acx_template.asm", 1, 0, _m, 3)
    VARIANTS[f"efds_{_m}"] = ("player_acx_template.asm", 1, 1, _m, 3)
    VARIANTS[f"huff_{_m}"] = ("player_acx_template.asm", 0, 0, _m, 4)
    VARIANTS[f"efh_{_m}"] = ("player_acx_template.asm", 1, 0, _m, 4)
    VARIANTS[f"efhs_{_m}"] = ("player_acx_template.asm", 1, 1, _m, 4)


def fmt_of(quality: str) -> int:
    v = VARIANTS[quality]
    return v[4] if len(v) > 4 else 0


# the shortest data of each format: just the end of the film
# HUFF: k1 = 2 one-nibble codes (bytes 1, 0); the END chunk 1, 0, 0 = nibbles 0 1 1
END_DATA = {0: bytes([0x80]), 1: bytes([0xFE, 0x00]), 2: bytes([0x00]), 3: bytes([0x00]),
            4: bytes([2, 0, 2, 1, 0, 0x01, 0x10])}
FILE_BASE = {"full": "player", "quarter": "player_quarter"}


def file_base(name: str) -> str:
    return FILE_BASE.get(name, f"player_{name}")


def fill_template(fps: int, data_file: str, prg_file: str, player_file: str = "player.asm",
                  title: str = "-", version: str = "0.9a", quality: str = "full",
                  end_mode: int = 0, timer: int = DEFAULT_TIMER) -> str:
    template, target, sound, mode = VARIANTS[quality][:4]
    fmt = VARIANTS[quality][4] if len(VARIANTS[quality]) > 4 else 0
    t = (RES / template).read_text(encoding="utf-8")
    for k, v in {"@FPS@": str(fps), "@DATA_FILE@": data_file, "@PRG_FILE@": prg_file,
                 "@PLAYER_FILE@": player_file, "@PRG_NAME@": Path(prg_file).stem.upper(),
                 "@TITLE@": title, "@VERSION@": version,
                 "@MODE@": str(MODES.get(mode, 0)), "@ENDMODE@": str(end_mode),
                 "@TARGET@": str(target), "@AUDIO@": str(sound),
                 "@TIMER@": str(timer), "@FORMAT@": str(fmt), "@ABANK@": "2", "@AENDBANK@": "3",
                 "@AENDHI@": "$80", "@LOWER@": "0", "@BGCOL@": "0", "@FGCOL@": "5", "@BDCOL@": "0",
                 "@NEEDPAGES@": "8", "@PREFILL@": "32", "@FIRST_T@": "1",
                 "@FIRST_S@": "0"}.items():
        t = t.replace(k, v)
    return t


def fill_cart(player_file: str, data_file: str, crt_file: str, banks: int, name: str = "ANIM8OR",
              cart_file: str = "cart.asm", title: str = "-", version: str = "0.9a") -> str:
    t = (RES / "easyflash_template.asm").read_text(encoding="utf-8")
    for k, v in {"@PLAYER_FILE@": player_file, "@DATA_FILE@": data_file,
                 "@CRT_FILE@": crt_file, "@BANKS@": str(banks), "@CRT_NAME@": name,
                 "@CART_FILE@": cart_file, "@TITLE@": title, "@VERSION@": version,
                 "@BUILD_HINT@": f"acme {cart_file}"}.items():
        t = t.replace(k, v)
    return t


_last_symbols: dict = {}


def _read_symbols(path: Path) -> None:
    _last_symbols.clear()
    for line in path.read_text(encoding="latin-1").splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\$([0-9a-fA-F]+)", line)
        if m:
            _last_symbols[m.group(1)] = int(m.group(2), 16)


def _acme(acme: str, cwd: str, main: str, initmem: int | None = None) -> None:
    cmd = [acme] + (["--initmem", str(initmem)] if initmem is not None else []) \
        + ["-l", "symbols.txt", main]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ACME failed:\n{r.stdout}\n{r.stderr}")
    _read_symbols(Path(cwd) / "symbols.txt")


def assemble(fps: int, data: bytes, acme: str, initmem: int | None = None,
             quality: str = "full", end_mode: int = 0) -> bytes:
    """ACME output (.prg bytes) for a program player with this frame rate and data."""
    with tempfile.TemporaryDirectory() as d:
        dp = Path(d)
        lines = [f"!byte {','.join(f'${b:02x}' for b in data[i:i + 20])}"
                 for i in range(0, len(data), 20)]
        (dp / "data.asm").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (dp / "player.asm").write_text(fill_template(fps, "data.asm", "out.prg", quality=quality,
                                                     end_mode=end_mode), encoding="utf-8")
        for inc in ("fastload_c64.asm", "fastload_drive.asm"):
            (dp / inc).write_bytes((RES / inc).read_bytes())
        _acme(acme, d, "player.asm", initmem)
        return (dp / "out.prg").read_bytes()


def assemble_cart(fps: int, acme: str, quality: str, end_mode: int = 1,
                  initmem: int | None = None) -> bytes:
    """ACME output (.crt bytes) for an EasyFlash player with one bank of END data."""
    with tempfile.TemporaryDirectory() as d:
        dp = Path(d)
        end = END_DATA[fmt_of(quality)]
        data = end + bytes([0xFF]) * (0x4000 - len(end))
        (dp / "data.bin").write_bytes(data)
        (dp / "player.asm").write_text(fill_template(fps, "data.bin", "out.prg", quality=quality,
                                                     end_mode=end_mode), encoding="utf-8")
        (dp / "cart.asm").write_text(fill_cart("player.asm", "data.bin", "out.crt", 1),
                                     encoding="utf-8")
        _acme(acme, d, "cart.asm", initmem)
        return (dp / "out.crt").read_bytes()


CRT_HEADER = 0x40
CHIP = 0x10 + 0x2000


def cart_bank0(crt: bytes) -> bytes:
    """ROML + ROMH of bank 0 (16 KB) from a .crt made by easyflash_template.asm."""
    roml = crt[CRT_HEADER + 0x10:CRT_HEADER + CHIP]
    romh = crt[CRT_HEADER + CHIP + 0x10:CRT_HEADER + 2 * CHIP]
    return roml + romh


def data_start_of(quality: str) -> int:
    """Where the animation data starts for this program player (from ACME's symbol list)."""
    assemble(FPS_RANGE[0], bytes([0x80]) if quality.startswith("acx") else bytes([0xFE, 0]),
             os.environ.get("ACME", "acme"), quality=quality)
    return _last_symbols.get("anim_start", DATA_START)


def _find_patches(mems: dict, base: bytes) -> list:
    diff = sorted({i for m in mems.values() for i in range(len(base)) if m[i] != base[i]})
    patches = []
    for off in diff:
        if all(m[off] == fps for fps, m in mems.items()):
            patches.append({"offset": off, "address": f"${LOAD + off:04x}", "kind": "fps"})
        elif all(m[off] == VSYNC_HZ - fps for fps, m in mems.items()):
            patches.append({"offset": off, "address": f"${LOAD + off:04x}",
                            "kind": "vsync_minus_fps"})
        else:
            raise RuntimeError(f"byte at offset {off} depends on FPS in an unknown way")
    return patches


def _endmode_patch(base: bytes, ask: bytes) -> dict:
    if len(ask) != len(base):
        raise RuntimeError("END_MODE changes the size of the player")
    diff = [i for i in range(len(base)) if ask[i] != base[i]]
    if len(diff) != 1 or base[diff[0]] != 0 or ask[diff[0]] != 1:
        raise RuntimeError("END_MODE must be exactly one byte (0 / 1)")
    return {"offset": diff[0], "address": f"${LOAD + diff[0]:04x}", "kind": "endmode"}


def build(acme: str, quality: str = "full") -> tuple[bytes, dict]:
    template, target, sound, mode = VARIANTS[quality][:4]
    if target == 1:
        return build_cart(acme, quality)
    acx = mode is not None
    # data = just LOOP (nibble formats) / just END (ACX: the gamma number 1 = one 1 bit)
    loop_only = END_DATA[fmt_of(quality)] if acx else END_DATA[1]
    builds = {fps: assemble(fps, loop_only, acme, quality=quality) for fps in FPS_RANGE}
    data_start = _last_symbols.get("anim_start", DATA_START)
    for fps, prg in builds.items():
        assert prg[:2] == bytes([LOAD & 0xFF, LOAD >> 8]), "unexpected load address"
        assert len(prg) == 2 + (data_start - LOAD) + len(loop_only), "unexpected layout"
    mems = {fps: prg[2:2 + data_start - LOAD] for fps, prg in builds.items()}
    base = mems[FPS_RANGE[0]]
    patches = _find_patches(mems, base)
    if acx:
        ask = assemble(FPS_RANGE[0], loop_only, acme, quality=quality,
                       end_mode=1)[2:2 + data_start - LOAD]
        patches.append(_endmode_patch(base, ask))
    # the real end of the code: fill the unused gap with $ff instead of 0
    marked = assemble(FPS_RANGE[0], loop_only, acme, initmem=255,
                      quality=quality)[2:2 + data_start - LOAD]
    # bytes of real code (the zero gaps, e.g. screen B in the text players, not counted)
    code_size = sum(1 for a, b in zip(marked, base) if not (a == 0xFF and b == 0))
    meta = {"comment": "generated by tools/build_player.py - do not edit",
            "quality": quality, "load_address": LOAD, "data_start": data_start,
            "vsync_hz": VSYNC_HZ, "fps_min": FPS_RANGE[0], "fps_max": FPS_RANGE[-1],
            "code_size": code_size, "fps_patches": patches}
    _look_meta(meta, LOAD)
    if "fl_drive" in _last_symbols:                       # the disk version
        sy = _last_symbols
        drive = sy["fl_drive"] - LOAD
        meta["disk_patch"] = {"needpages": sy["needpages"] - LOAD,
                              "prefill": sy["prefill"] - LOAD,
                              "first_t": drive + sy["dl_first_t"] - 0x0500,
                              "first_s": drive + sy["dl_first_s"] - 0x0500,
                              "ring_lo": sy["RING_LO"], "ring_hi": sy["RING_HI"]}
    return base, meta


LOOK_NAMES = ("d018tab", "bgcol", "fgcol", "bdcol")


def _look_meta(meta: dict, load: int) -> None:
    """PETSCII: where the character set ($d018 values) and colours are."""
    if all(n in _last_symbols for n in LOOK_NAMES):
        meta["look_patch"] = {n: _last_symbols[n] - load for n in LOOK_NAMES}


def build_cart(acme: str, quality: str) -> tuple[bytes, dict]:
    """Bank 0 of the EasyFlash cartridge (16 KB) and its description."""
    sound = VARIANTS[quality][2]
    banks = {fps: cart_bank0(assemble_cart(fps, acme, quality, end_mode=0)) for fps in FPS_RANGE}
    player_end = _last_symbols["player_end"]
    base = banks[FPS_RANGE[0]]
    romh = base[0x2000:]
    if any(b[0x2000:] != romh for b in banks.values()):
        raise RuntimeError("the start code depends on the frame rate")
    patches = _find_patches({f: b[:0x2000] for f, b in banks.items()}, base[:0x2000])
    ask = cart_bank0(assemble_cart(FPS_RANGE[0], acme, quality, end_mode=1))
    patches.append(_endmode_patch(base[:0x2000], ask[:0x2000]))
    meta = {"comment": "generated by tools/build_player.py - do not edit",
            "quality": quality, "target": "easyflash", "sound": bool(sound),
            "load_address": LOAD, "player_end": player_end,
            "code_size": player_end - LOAD, "vsync_hz": VSYNC_HZ,
            "fps_min": FPS_RANGE[0], "fps_max": FPS_RANGE[-1], "fps_patches": patches}
    _look_meta(meta, LOAD)
    if sound:
        names = ("timer_lo", "timer_hi", "abank0", "aend_bank", "aend_hi")
        meta["sound_patch"] = {n: _last_symbols[n] - LOAD for n in names}
        if base[_last_symbols["timer_lo"] - LOAD] != (DEFAULT_TIMER - 1) & 0xFF:
            raise RuntimeError("timer byte not found")
    return base, meta


def main() -> int:
    acme = os.environ.get("ACME", "acme")
    status = 0
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    for quality in VARIANTS:
        if only and quality not in only:
            continue
        base, meta = build(acme, quality)
        bin_path = RES / f"{file_base(quality)}.bin"
        json_path = RES / f"{file_base(quality)}.json"
        js = json.dumps(meta, indent=2) + "\n"
        if "--check" in sys.argv:
            ok = (bin_path.exists() and bin_path.read_bytes() == base
                  and json_path.read_text(encoding="utf-8") == js)
            print(f"{bin_path.name} / {json_path.name} are", "up to date" if ok else "OUT OF DATE")
            status |= 0 if ok else 1
            continue
        bin_path.write_bytes(base)
        json_path.write_text(js, encoding="utf-8")
        print(f"wrote {bin_path.name} ({meta['code_size']} bytes of code), "
              f"{len(meta['fps_patches'])} patched bytes")
    return status


if __name__ == "__main__":
    sys.exit(main())
