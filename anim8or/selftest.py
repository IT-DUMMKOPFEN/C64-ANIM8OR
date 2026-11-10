"""Self test of a built app:  C64-ANIM8OR --self-test [video.mp4]

Used by the build pipeline to check that the packaged program contains
everything: Qt, image processing, the packer, the player and (with a video
argument) the FFmpeg video import. Exit code 0 = OK.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def log(msg: str) -> None:
    """Print, and also append to $SELFTEST_LOG (windowed apps have no console)."""
    print(msg)
    path = os.environ.get("SELFTEST_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def _demo_gif(path: Path) -> None:
    pal = [0, 0, 0, 255, 255, 255] + [0] * (254 * 3)
    frames = []
    for x in range(0, 30, 3):
        a = np.zeros((25, 40), np.uint8)
        a[8:17, x:x + 10] = 1
        im = Image.fromarray(a, "P")
        im.putpalette(pal)
        frames.append(im)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=150, loop=0)


def run(argv: list[str]) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from .core import decoder, packer
    from .core.imageproc import quarter_symbols
    from .ui.dialogs import HelpDialog, InfoDialog
    from .ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(argv[:1])
    win = MainWindow(synchronous=True)
    win.set_target("prg")                       # the defaults, whatever was saved
    win.set_sound("off")
    win.set_packer("nibble")
    win.set_colours("bw")
    win.steady_combo.setCurrentIndex(0)
    win.set_quality("full")
    win.show()
    with tempfile.TemporaryDirectory() as d:
        gif = Path(d) / "selftest.gif"
        _demo_gif(gif)
        win.open_file(str(gif))
        assert win.result is not None and win.result.frames > 0, "GIF import failed"
        files = win.export_to(Path(d) / "out", "selftest")
        assert files is not None, "export failed"
        prg = files.prg.read_bytes()
        assert prg[:2] == b"\x01\x08"
        data = prg[2 + 0x1000 - 0x0801:]
        frames = decoder.expand(decoder.decode(data))
        assert frames == [f.tobytes() for f in win.result.bits], "PRG data check failed"
        log(f"GIF -> PRG ok: {win.result.frames} frames, {len(data)} bytes")
        win.set_quality("quarter")
        assert win.result.bits.shape[1:] == (50, 80), "quarter-block conversion failed"
        files = win.export_to(Path(d) / "out", "selftest_quarter")
        assert files is not None, "quarter-block export failed"
        data = files.prg.read_bytes()[2 + 0x1000 - 0x0801:]
        frames = decoder.expand(decoder.decode(data, quarter=True))
        assert frames == [f.tobytes() for f in quarter_symbols(win.result.bits)], \
            "quarter-block PRG data check failed"
        log(f"GIF -> PRG (quarter blocks) ok: {win.result.frames} frames, {len(data)} bytes")
        win.set_quality("full")
        from .core import cruncher, prg as prgmod
        for mode in ("bw", "colour"):
            win.set_packer("acx")
            win.set_colours(mode)
            files = win.export_to(Path(d) / "out", f"selftest_acx_{mode}")
            assert files is not None, f"ACX export failed ({mode})"
            start = prgmod.data_start(prgmod.player_key(crunch_mode=mode))
            data = files.prg.read_bytes()[2 + start - 0x0801:]
            frames = cruncher.expand(cruncher.decode(data, mode))
            assert frames == [f.tobytes() for f in win.result.cells], f"ACX check failed ({mode})"
            log(f"GIF -> PRG (ACX cruncher, {mode}) ok: {win.result.frames} frames, {len(data)} bytes")
        from .core import turbo
        win.set_packer("turbo")
        win.set_colours("colour")
        files = win.export_to(Path(d) / "out", "selftest_turbo")
        assert files is not None, "TURBO export failed"
        start = prgmod.data_start(prgmod.player_key(crunch_mode="colour", turbo=True))
        data = files.prg.read_bytes()[2 + start - 0x0801:]
        frames = turbo.expand(turbo.decode(data, "colour"))
        assert frames == [f.tobytes() for f in win.result.cells], "TURBO check failed"
        log(f"GIF -> PRG (TURBO, colour) ok: {win.result.frames} frames, {len(data)} bytes")
        win.set_packer("acx")
        from .core import easyflash as efmod
        win.set_target("easyflash")
        files = win.export_to(Path(d) / "out", "selftest_ef")
        assert files is not None, "EasyFlash export failed"
        chips = efmod.read_crt(files.crt.read_bytes())
        data = b"".join(chips[(b, a)] for b in range(1, 1 + len(chips) // 2 - 1)
                        for a in (0x8000, 0xA000))
        frames = cruncher.expand(cruncher.decode(data, win.result.settings.crunch_mode))
        assert frames == [f.tobytes() for f in win.result.cells], "EasyFlash check failed"
        log(f"GIF -> CRT (EasyFlash) ok: {win.result.frames} frames, {len(files.crt.read_bytes())} bytes")
        from .core import d64 as d64mod
        win.set_target("d64")
        win.set_packer("delta")
        files = win.export_to(Path(d) / "out", "selftest_disk")
        assert files is not None, "D64 export failed"
        img = files.d64.read_bytes()
        assert len(img) == d64mod.IMAGE_SIZE, "D64 size"
        assert files.prg.read_bytes()[:2] == bytes([1, 8]), "D64 player"
        log(f"GIF -> D64 (DELTA) ok: {win.result.frames} frames, {len(img)} bytes")
        win.set_target("prg")
        win.set_colours("bw")
        win.set_packer("nibble")
        videos = [a for a in argv[1:] if not a.startswith("-")]
        for v in videos:
            win.open_file(v)
            assert win.result is not None and win.result.frames > 0, f"video import failed: {v}"
            assert win.result.size <= packer.DATA_LIMIT
            log(f"video ok: {Path(v).name}, {win.clip.width}x{win.clip.height}, "
                  f"{win.result.frames} frames")
    for name in ("day", "night"):
        win.apply_theme(name)
        HelpDialog(name).close()
        InfoDialog(name).close()
    win.close()
    app.processEvents()
    log("SELF TEST PASSED")
    return 0


def main() -> int:
    try:
        return run(sys.argv)
    except Exception as e:  # noqa: BLE001
        import traceback
        log(traceback.format_exc())
        log(f"SELF TEST FAILED: {e}")
        return 1
