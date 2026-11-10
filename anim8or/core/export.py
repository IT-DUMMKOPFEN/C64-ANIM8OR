"""Export: NAME_data.asm, NAME_player.asm and NAME.prg."""

from __future__ import annotations

import numpy as np

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .. import APP_NAME, AUTHOR, VERSION
from . import cruncher, decoder, easyflash, packer, prg, turbo
from .imageproc import quarter_symbols
from .prg import RESOURCES, build_prg

ACX_MODE_NUMBER = {"bw": 0, "quarter": 1, "grey": 2, "colour": 3, "petscii": 4,
                   "petscii_mono": 5}
MODE_TEXT = {"bw": "black/white, full blocks 40 x 25",
             "quarter": "black/white, quarter blocks 80 x 50",
             "grey": "5 grey levels, 40 x 25 cells (bitmap mode)",
             "colour": "16 colours, 40 x 25 cells (bitmap mode)",
             "petscii": "PETSCII, a character + a colour per cell",
             "petscii_mono": "PETSCII in one colour, a character per cell"}


class ExportError(Exception):
    pass


@dataclass
class ExportFiles:
    data_asm: Path
    player_asm: Path
    prg: Path

    def all(self) -> list[Path]:
        return [self.data_asm, self.player_asm, self.prg]


def safe_base_name(name: str) -> str:
    """Letters, digits, '-' and '_' only (safe for ACME and every file system)."""
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_")
    return base[:40] or "animation"


def files_for(folder: Path, base: str) -> ExportFiles:
    return ExportFiles(folder / f"{base}_data.asm", folder / f"{base}_player.asm",
                       folder / f"{base}.prg")


def player_source(fps: int, base: str, title: str, quarter: bool = False,
                  crunch_mode: str | None = None, end_mode: int = 0, target: int = 0,
                  sound: bool = False, timer: int = 123, abank: int = 2, aend_bank: int = 3,
                  aend_hi: int = 0x80, fmt: int = 0, look: dict | None = None,
                  disk: dict | None = None) -> str:
    if crunch_mode is not None or target == 1:
        name = "player_acx_template.asm"
    else:
        name = "player_quarter_template.asm" if quarter else "player_template.asm"
    t = (RESOURCES / name).read_text(encoding="utf-8")
    values = {"@FPS@": str(fps), "@DATA_FILE@": f"{base}_data.asm",
              "@PRG_FILE@": f"{base}.prg", "@PLAYER_FILE@": f"{base}_player.asm",
              "@PRG_NAME@": base.upper(), "@TITLE@": title or base, "@VERSION@": VERSION,
              "@MODE@": str(ACX_MODE_NUMBER.get(crunch_mode or "bw")),
              "@ENDMODE@": str(1 if end_mode else 0),
              "@TARGET@": str(target), "@AUDIO@": str(1 if sound else 0),
              "@TIMER@": str(timer), "@FORMAT@": str(fmt), "@ABANK@": str(abank),
              "@AENDBANK@": str(aend_bank),
              "@AENDHI@": f"${aend_hi:02x}",
              "@LOWER@": str(int((look or {}).get("lower", 0))),
              "@BGCOL@": str((look or {}).get("bg", 0)),
              "@FGCOL@": str((look or {}).get("fg", 5)),
              "@BDCOL@": str((look or {}).get("border", (look or {}).get("bg", 0))),
              "@NEEDPAGES@": str((disk or {}).get("needpages", 8)),
              "@PREFILL@": str((disk or {}).get("prefill", 32)),
              "@FIRST_T@": str((disk or {}).get("first_t", 1)),
              "@FIRST_S@": str((disk or {}).get("first_s", 0))}
    for k, v in values.items():
        t = t.replace(k, v)
    return t


def data_source(data: bytes, fps: int, frames: int, title: str, quarter: bool = False,
                crunch_mode: str | None = None, turbo_fmt: int = 0) -> str:
    if crunch_mode is not None:
        key = prg.player_key(crunch_mode=crunch_mode, turbo=turbo_fmt)
        fmt = {0: "ACX cruncher", 2: "TURBO", 3: "DELTA", 4: "DELTA + Huffman"}[
            2 if turbo_fmt is True else int(turbo_fmt)] + " (C64-ANIM8OR)"
        quality = MODE_TEXT[crunch_mode]
        limit = prg.data_limit(key)
        where = f"${prg.data_start(key):04x}"
    else:
        fmt = f"packer format version {4 if quarter else 3}"
        quality = "quarter blocks, 80 x 50" if quarter else "full blocks, 40 x 25"
        limit = packer.DATA_LIMIT
        where = f"${packer.DATA_START:04x}"
    head = [
        f"; {APP_NAME} {VERSION} - animation data, {fmt}",
        f"; Idea and nibble packer by {AUTHOR}",
        f"; Animation : {title}",
        f"; Quality   : {quality}",
        f"; Frames    : {frames} at {fps} fps ({frames / fps:.1f} s)",
        f"; Size      : {len(data)} bytes (of {limit} available, starting at {where})",
        f"; Created   : {date.today().isoformat()}",
        "; Included by the player with !source. The format is described in the Help.",
        "",
    ]
    return "\n".join(head) + packer.data_to_asm(data)


def verify(data: bytes, bits, quarter: bool = False, crunch_mode: str | None = None,
           turbo_fmt: int = 0) -> None:
    """The packed data must decode to exactly the frames that were packed.

    bits: (n, 25, 40) points for full blocks, (n, 50, 80) for quarter blocks,
    (n, 25, 40) symbols for grey / colour.
    """
    try:
        if turbo_fmt:
            decoded = decode_any(data, crunch_mode, int(turbo_fmt), None)
        elif crunch_mode is not None:
            decoded = cruncher.expand(cruncher.decode(data, crunch_mode))
        else:
            decoded = decoder.expand(decoder.decode(data, quarter=quarter))
    except (decoder.DecodeError, cruncher.DecodeError, turbo.DecodeError) as e:
        raise ExportError(f"internal check failed: {e}") from e
    expected = [f.tobytes() for f in _cells(bits, quarter, crunch_mode)]
    if decoded != expected:
        raise ExportError("internal check failed: the packed data does not decode to the frames")


def decode_any(data: bytes, mode: str, fmt: int, bank: int | None) -> list[bytes]:
    """Decode TURBO (2), DELTA (3) or HUFF (4) data to one entry per frame."""
    if fmt == 4:
        from . import huff
        data = huff.unpack_stream(data, bank)
        fmt, bank = 3, None
    return turbo.expand(turbo.decode(data, mode, bank=bank, delta=fmt == 3))


def _cells(bits, quarter: bool, crunch_mode: str | None):
    if crunch_mode == "petscii_mono" and np.asarray(bits).ndim == 4:
        return np.asarray(bits)[:, 0]                       # the characters only
    return quarter_symbols(bits) if quarter else bits


def export(data: bytes, bits, fps: int, folder: str | Path, base: str,
           title: str = "", quarter: bool = False, crunch_mode: str | None = None,
           end_mode: int = 0, turbo_fmt: int = 0, look: dict | None = None) -> ExportFiles:
    """Write the three files.

    quarter=True: quarter-block data (format v4) and its player.
    crunch_mode (bw, quarter, grey, colour): ACX cruncher data and the ACX player;
    end_mode 1 = ask PLAY AGAIN? (Y/N) at the end instead of looping.
    """
    if len(bits) == 0:
        raise ExportError("There are no frames to export.")
    limit = packer.DATA_LIMIT if crunch_mode is None else \
        prg.data_limit(prg.player_key(crunch_mode=crunch_mode, turbo=turbo_fmt))
    if len(data) > limit:
        raise ExportError(
            f"The animation needs {len(data):,} bytes, but only {limit:,} "
            "bytes of C64 memory are available. Use 'Fit to memory'.")
    verify(data, bits, quarter, crunch_mode, turbo_fmt)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = safe_base_name(base)
    files = files_for(folder, base)
    title = re.sub(r"[^ -~]+", "?", title or base)[:60]       # plain ASCII for ACME
    files.data_asm.write_text(data_source(data, fps, len(bits), title, quarter, crunch_mode,
                                          turbo_fmt),
                              encoding="utf-8", newline="\n")
    files.player_asm.write_text(player_source(fps, base, title, quarter, crunch_mode, end_mode,
                                              fmt=int(turbo_fmt), look=look),
                                encoding="utf-8", newline="\n")
    files.prg.write_bytes(build_prg(data, fps, quarter, crunch_mode, end_mode, turbo=turbo_fmt,
                                    look=look))
    return files


# ---------------------------------------------------------------------------
# EasyFlash cartridge
# ---------------------------------------------------------------------------

@dataclass
class CartFiles:
    crt: Path
    cart_asm: Path
    player_asm: Path
    data_bin: Path
    build_sh: Path
    build_bat: Path

    def all(self) -> list[Path]:
        return [self.crt, self.cart_asm, self.player_asm, self.data_bin,
                self.build_sh, self.build_bat]


def cart_files_for(folder: Path, base: str) -> CartFiles:
    return CartFiles(folder / f"{base}.crt", folder / f"{base}_cart.asm",
                     folder / f"{base}_player.asm", folder / f"{base}_data.bin",
                     folder / f"{base}_build.sh", folder / f"{base}_build.bat")


CHIPS_PER_PART = 7


def cart_parts(banks: int) -> int:
    return (2 + 2 * banks + CHIPS_PER_PART - 1) // CHIPS_PER_PART


def cart_source(base: str, title: str, banks: int, name: str) -> str:
    parts = cart_parts(banks)
    hint = (f"acme {base}_cart.asm     ->  {base}.crt" if parts == 1 else
            f"{parts} parts: run {base}_build.sh (Mac, Linux) or {base}_build.bat (Windows)")
    t = (RESOURCES / "easyflash_template.asm").read_text(encoding="utf-8")
    for k, v in {"@PLAYER_FILE@": f"{base}_player.asm", "@DATA_FILE@": f"{base}_data.bin",
                 "@CRT_FILE@": f"{base}.crt", "@CART_FILE@": f"{base}_cart.asm",
                 "@BANKS@": str(banks), "@CRT_NAME@": name, "@TITLE@": title or base,
                 "@VERSION@": VERSION, "@BUILD_HINT@": hint}.items():
        t = t.replace(k, v)
    return t


def build_scripts(base: str, banks: int) -> tuple[str, str]:
    """(shell script, Windows batch file) that build NAME.crt with ACME."""
    parts = cart_parts(banks)
    names = [f"{base}.crt.part{p:02d}" for p in range(parts)]
    sh = ["#!/bin/sh", f"# Builds {base}.crt from {base}_cart.asm with ACME "
          f"({parts} part{'s' if parts > 1 else ''}).", "set -e", 'cd "$(dirname "$0")"']
    bat = ["@echo off", f"rem Builds {base}.crt from {base}_cart.asm with ACME.", "cd /d %~dp0"]
    if parts == 1:
        sh.append(f"acme {base}_cart.asm")
        bat.append(f"acme {base}_cart.asm")
    else:
        for p, n in enumerate(names):
            sh.append(f"acme -DPART={p} -o {n} {base}_cart.asm")
            bat.append(f"acme -DPART={p} -o {n} {base}_cart.asm || exit /b 1")
        sh.append(f"cat {' '.join(names)} > {base}.crt")
        sh.append(f"rm {' '.join(names)}")
        bat.append(f"copy /b {'+'.join(names)} {base}.crt >nul")
        bat.append(f"del {' '.join(names)}")
    sh.append(f'echo "{base}.crt built"')
    bat.append(f"echo {base}.crt built")
    return "\n".join(sh) + "\n", "\r\n".join(bat) + "\r\n"


def verify_cart(data: bytes, bits, crunch_mode: str, quarter: bool, nibble: bool = False) -> None:
    """The picture stream must decode to the frames that went in."""
    expected = [f.tobytes() for f in _cells(bits, quarter, crunch_mode)]
    try:
        if nibble >= 2:
            decoded = decode_any(data, crunch_mode, int(nibble), easyflash.BANK_SIZE)
        elif nibble:
            decoded = decoder.expand(decoder.decode(data, quarter=quarter))
        else:
            decoded = cruncher.expand(cruncher.decode(data, crunch_mode))
    except (cruncher.DecodeError, decoder.DecodeError, turbo.DecodeError) as e:
        raise ExportError(f"internal check failed: {e}") from e
    if decoded != expected:
        raise ExportError("internal check failed: the data does not decode to the frames")


def export_easyflash(data: bytes, bits, fps: int, folder: str | Path, base: str,
                     title: str = "", crunch_mode: str = "bw", quarter: bool = False,
                     period: int | None = None, sound: bytes | None = None,
                     end_mode: int = 1, nibble: bool = False,
                     look: dict | None = None) -> CartFiles:
    """Write NAME.crt, NAME_cart.asm (builds the .crt with ACME), NAME_player.asm,
    NAME_data.bin (picture, then the sound from a new bank) and the build scripts.
    data: the picture stream; sound: packed 4-bit samples (None = no sound);
    period: the sample period in cycles."""
    if len(bits) == 0:
        raise ExportError("There are no frames to export.")
    snd = sound if period else None
    lay = easyflash.layout(data, snd)
    if len(lay.data) > easyflash.DATA_LIMIT:
        raise ExportError(
            f"The animation needs {len(lay.data):,} bytes, but the EasyFlash holds only "
            f"{easyflash.DATA_LIMIT:,} bytes. Use 'Fit to memory'.")
    verify_cart(data, bits, crunch_mode, quarter, nibble)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = safe_base_name(base)
    files = cart_files_for(folder, base)
    title = re.sub(r"[^ -~]+", "?", title or base)[:60]
    name = easyflash.crt_name(title).decode("ascii")
    padded = easyflash.padded_data(lay.data)
    banks = len(padded) // easyflash.BANK_SIZE
    timer = period or 123
    files.player_asm.write_text(
        player_source(fps, base, title, quarter, crunch_mode, end_mode, target=1,
                      sound=bool(snd), timer=timer, abank=lay.sound_bank or 2,
                      aend_bank=lay.end_bank or 3, aend_hi=lay.end_hi or 0x80,
                      fmt=int(nibble), look=look),
        encoding="utf-8", newline="\n")
    files.cart_asm.write_text(cart_source(base, title, banks, name), encoding="utf-8",
                              newline="\n")
    files.data_bin.write_bytes(padded)
    sh, bat = build_scripts(base, banks)
    files.build_sh.write_text(sh, encoding="utf-8", newline="\n")
    files.build_sh.chmod(0o755)
    files.build_bat.write_bytes(bat.encode("ascii"))
    files.crt.write_bytes(easyflash.build_crt(data, crunch_mode, fps, snd, timer,
                                              end_mode, title, nibble, look))
    return files


# ---------------------------------------------------------------------------
# D64 disk
# ---------------------------------------------------------------------------

@dataclass
class DiskFiles:
    d64: Path
    player_asm: Path
    prg: Path
    data_bin: Path
    loader_c64: Path
    loader_drive: Path

    def all(self) -> list[Path]:
        return [self.d64, self.player_asm, self.prg, self.data_bin,
                self.loader_c64, self.loader_drive]


def disk_files_for(folder: Path, base: str) -> DiskFiles:
    return DiskFiles(folder / f"{base}.d64", folder / f"{base}_player.asm",
                     folder / f"{base}.prg", folder / f"{base}_data.bin",
                     folder / "fastload_c64.asm", folder / "fastload_drive.asm")


def d64_title(title: str) -> str:
    """The disk name: 16 characters, letters, digits, space and a few signs."""
    t = re.sub(r"[^A-Z0-9 .!-]+", " ", title.upper()).strip()
    return (t or "ANIM8OR")[:16]


def export_d64(data: bytes, bits, fps: int, folder: str | Path, base: str,
               title: str = "", crunch_mode: str = "bw", fmt: int = 0,
               end_mode: int = 0, frame_info: list | None = None) -> DiskFiles:
    """Write NAME.d64 (player "ANIM8OR" + "ANIM8OR DATA"), NAME_player.asm (with
    fastload_c64.asm and fastload_drive.asm it builds NAME.prg with ACME - the
    player on the disk), NAME.prg and NAME_data.bin (the data file)."""
    from . import disk
    if len(bits) == 0:
        raise ExportError("There are no frames to export.")
    if frame_info is None:
        raise ExportError("internal: the frame list is missing")
    quarter = crunch_mode == "quarter"
    if fmt:
        verify(data, bits, quarter, crunch_mode, fmt)
    else:
        verify(data, bits, quarter, crunch_mode)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = safe_base_name(base)
    files = disk_files_for(folder, base)
    title = re.sub(r"[^ -~]+", "?", title or base)[:60]
    try:
        img, player, values = disk.build(data, fps, crunch_mode, fmt, end_mode, frame_info,
                                         d64_title(title))
    except disk.DiskError as e:
        raise ExportError(f"The animation does not fit on the disk: {e}. "
                          "Use 'Fit to memory'.") from e
    src = player_source(fps, base, title, quarter, crunch_mode, end_mode, target=2,
                        fmt=int(fmt), disk=values)
    src = src.replace(f'!source "{base}_data.asm"', "; (no data: it streams from the disk)")
    start = next(x for x in src.splitlines() if x.startswith(";   Start:"))
    src = src.replace(start, "\n".join([
        f';   Start:      the disk {base}.d64: LOAD"*",8,1  then  RUN',
        ";               (VICE: with true drive emulation, the 1541 runs the loader)",
        f";   Disk:       the data starts at track {values['first_t']} sector "
        f"{values['first_s']}; a changed player",
        f";               onto the disk: c1541 {base}.d64 -delete anim8or "
        f"-write {base}.prg anim8or"]))
    files.player_asm.write_text(src, encoding="utf-8", newline="\n")
    for name, path in (("fastload_c64.asm", files.loader_c64),
                       ("fastload_drive.asm", files.loader_drive)):
        path.write_text((RESOURCES / name).read_text(encoding="utf-8"), encoding="utf-8",
                        newline="\n")
    files.prg.write_bytes(player)
    files.data_bin.write_bytes(data)
    files.d64.write_bytes(img)
    return files
