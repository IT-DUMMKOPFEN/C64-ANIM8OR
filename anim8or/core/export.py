"""Export: NAME_data.asm, NAME_player.asm and NAME.prg."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .. import APP_NAME, AUTHOR, VERSION
from . import decoder, packer
from .prg import RESOURCES, build_prg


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


def player_source(fps: int, base: str, title: str) -> str:
    t = (RESOURCES / "player_template.asm").read_text(encoding="utf-8")
    values = {"@FPS@": str(fps), "@DATA_FILE@": f"{base}_data.asm",
              "@PRG_FILE@": f"{base}.prg", "@PLAYER_FILE@": f"{base}_player.asm",
              "@PRG_NAME@": base.upper(), "@TITLE@": title or base, "@VERSION@": VERSION}
    for k, v in values.items():
        t = t.replace(k, v)
    return t


def data_source(data: bytes, fps: int, frames: int, title: str) -> str:
    head = [
        f"; {APP_NAME} {VERSION} - animation data, packer format version 3",
        f"; Idea and packer by {AUTHOR}",
        f"; Animation : {title}",
        f"; Frames    : {frames} at {fps} fps ({frames / fps:.1f} s)",
        f"; Size      : {len(data)} bytes (of {packer.DATA_LIMIT} available)",
        f"; Created   : {date.today().isoformat()}",
        "; Included by the player with !source. The format is described in the Help.",
        "",
    ]
    return "\n".join(head) + packer.data_to_asm(data)


def verify(data: bytes, bits) -> None:
    """The packed data must decode to exactly the frames that were packed."""
    try:
        decoded = decoder.expand(decoder.decode(data))
    except decoder.DecodeError as e:
        raise ExportError(f"internal check failed: {e}") from e
    expected = [f.tobytes() for f in bits]
    if decoded != expected:
        raise ExportError("internal check failed: the packed data does not decode to the frames")


def export(data: bytes, bits, fps: int, folder: str | Path, base: str,
           title: str = "") -> ExportFiles:
    if len(bits) == 0:
        raise ExportError("There are no frames to export.")
    if len(data) > packer.DATA_LIMIT:
        raise ExportError(
            f"The animation needs {len(data):,} bytes, but only {packer.DATA_LIMIT:,} "
            "bytes of C64 memory are available. Use 'Fit to memory'.")
    verify(data, bits)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = safe_base_name(base)
    files = files_for(folder, base)
    title = re.sub(r"[^ -~]+", "?", title or base)[:60]       # plain ASCII for ACME
    files.data_asm.write_text(data_source(data, fps, len(bits), title), encoding="utf-8",
                              newline="\n")
    files.player_asm.write_text(player_source(fps, base, title), encoding="utf-8", newline="\n")
    files.prg.write_bytes(build_prg(data, fps))
    return files
