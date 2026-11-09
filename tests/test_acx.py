"""The ACX cruncher: format, players (ACME, emulated 6502), grey and colour modes."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import ROOT, acme_path, have_module, make_gif

from anim8or.core import cruncher, export, packer, prg, project, video
from anim8or.core.imageproc import (Adjustments, symbols_to_rgb, to_colour_symbols,
                                    to_grey_symbols)

SYMTAB = {
    "bw": [0x20, 0xA0],
    "quarter": [0x60, 0x7E, 0x7C, 0xE2, 0x7B, 0x61, 0xFF, 0xEC,
                0x6C, 0x7F, 0xE1, 0xFB, 0x62, 0xFC, 0xFE, 0xA0],
    "grey": [0, 11, 12, 15, 1],
    "colour": list(range(16)),
}
TOP = {"bw": 2, "quarter": 16, "grey": 5, "colour": 16}


def video_like(mode: str, n: int, seed: int = 3) -> list[np.ndarray]:
    """Moving shapes, a panning background, some noise and repeated frames."""
    rng = np.random.default_rng(seed)
    top = TOP[mode]
    yy, xx = np.mgrid[0:25, 0:40]
    bg = rng.integers(0, top, (25, 80))
    out = []
    for k in range(n):
        f = bg[:, k % 40:k % 40 + 40].copy()
        f[((xx - 5 - k) ** 2 + (yy - 12) ** 2) < 30] = top - 1
        f[18:22, 30 - k % 20:36 - k % 20] = 0
        if k % 7 == 3:
            f[rng.random((25, 40)) < 0.1] = rng.integers(0, top)
        out.append(f.astype(np.uint8))
        if k % 5 == 0:
            out.append(out[-1].copy())              # held frame
    return out


def expected_screens(frames, mode: str) -> list[bytes]:
    tab = np.array(SYMTAB[mode], np.uint8)
    screens = [tab[f.reshape(-1)].tobytes() for f in frames]
    return [screens[0]] + [b for a, b in zip(screens, screens[1:]) if b != a]


class CruncherFormatTest(unittest.TestCase):
    def test_roundtrip_all_modes(self):
        for mode in cruncher.MODES:
            frames = video_like(mode, 40)
            data, st = cruncher.crunch(frames, mode)
            out = cruncher.expand(cruncher.decode(data, mode))
            self.assertEqual(out, [f.tobytes() for f in frames], mode)
            self.assertGreater(st.cells["prev"] + st.cells["move"], 0)

    def test_noise_and_long_holds(self):
        rng = np.random.default_rng(5)
        for mode in cruncher.MODES:
            a = rng.integers(0, TOP[mode], 1000).astype(np.uint8)
            b = rng.integers(0, TOP[mode], 1000).astype(np.uint8)
            frames = [a] * 600 + [b] + [a]
            data, st = cruncher.crunch(frames, mode)
            self.assertEqual(cruncher.expand(cruncher.decode(data, mode)),
                             [f.tobytes() for f in frames])
            self.assertEqual(st.frames, 5)          # 600 = 256 + 256 + 88 ticks

    def test_first_frame_does_not_use_the_previous_one(self):
        frames = video_like("bw", 6)
        data, _ = cruncher.crunch(frames, "bw")
        r = cruncher.BitReader(data)
        self.assertGreaterEqual(r.gamma(), 2)
        r.value(3)
        self.assertEqual(r.bit(), 1)                # the first token is not PREV

    def test_gamma_and_bits(self):
        w = cruncher.BitWriter()
        values = [1, 2, 3, 4, 7, 8, 255, 256, 1000, 65535]
        for v in values:
            w.gamma(v)
            self.assertEqual(cruncher.gamma_len(v), 2 * (v.bit_length() - 1) + 1)
        w.value(5, 3)
        r = cruncher.BitReader(w.getvalue())
        self.assertEqual([r.gamma() for _ in values], values)
        self.assertEqual(r.value(3), 5)
        for d in (-123, -40, -1, 1, 2, 41, 123):
            self.assertEqual(cruncher.unzigzag(cruncher.zigzag(d)), d)

    def test_smaller_than_the_nibble_packer(self):
        for mode, quarter in (("bw", False), ("quarter", True)):
            frames = video_like(mode, 60)
            acx, _ = cruncher.crunch(frames, mode)
            nib, _ = packer.pack(([bytes(r) for r in f] for f in frames), quarter=quarter)
            self.assertLess(len(acx), len(nib) * 0.8, mode)

    def test_size_if_finished(self):
        c = cruncher.Cruncher(mode="colour")
        frames = video_like("colour", 20)
        for f in frames:
            c.add_frame(f)
            est = c.size_if_finished()
        self.assertEqual(est, len(c.finish()))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            cruncher.crunch([np.full(1000, 5, np.uint8)], "grey")
        with self.assertRaises(ValueError):
            cruncher.crunch([np.zeros(999, np.uint8)], "bw")


class ColourTest(unittest.TestCase):
    def test_grey_levels(self):
        g = np.array([0, 36, 37, 100, 160, 220, 255], float)
        self.assertEqual(to_grey_symbols(g).tolist(), [0, 0, 1, 2, 3, 4, 4])

    def test_colours_find_the_palette(self):
        from anim8or.core.imageproc import C64_PALETTE
        rgb = C64_PALETTE.astype(np.uint8)[None, :, :]
        self.assertEqual(to_colour_symbols(rgb, Adjustments()).ravel().tolist(), list(range(16)))
        back = symbols_to_rgb(np.arange(16, dtype=np.uint8)[None, :], "colour")
        self.assertTrue(np.array_equal(back, rgb))

    def test_settings_rules(self):
        with self.assertRaises(ValueError):
            project.Settings(colours="grey")                    # needs the cruncher
        with self.assertRaises(ValueError):
            project.Settings(packer="acx", colours="colour", quality="quarter")
        s = project.Settings(packer="acx", colours="colour")
        self.assertEqual(s.crunch_mode, "colour")
        self.assertTrue(s.bitmap)
        self.assertGreater(project.data_limit(s), 45000)

    def test_convert_and_fit_colour_gif(self):
        with tempfile.TemporaryDirectory() as d:
            rng = np.random.default_rng(2)
            frames = [rng.integers(0, 2, (25, 40)).astype(np.uint8) for _ in range(30)]
            gif = make_gif(Path(d) / "n.gif", frames, 100)
            clip = video.load(str(gif))
            for colours in ("grey", "colour"):
                s = project.Settings(fps=10, packer="acx", colours=colours)
                r = project.convert(clip, s)
                self.assertEqual(r.bits.shape, (30, 25, 40))
                self.assertEqual(cruncher.expand(cruncher.decode(r.data, colours)),
                                 [f.tobytes() for f in r.cells])
                limit = r.size // 2
                short = project.fit_by_shortening(clip, s, limit)
                self.assertLessEqual(project.convert(clip, short).size, limit)


class AcxPrgTest(unittest.TestCase):
    def test_layout_and_limits(self):
        for mode in cruncher.MODES:
            key = prg.player_key(crunch_mode=mode)
            data, _ = cruncher.crunch(video_like(mode, 5), mode)
            p = prg.build_prg(data, 7, crunch_mode=mode, end_mode=1)
            start = prg.data_start(key)
            self.assertEqual(p[:2], b"\x01\x08")
            self.assertEqual(p[2 + start - 0x0801:], data)
            end = 0xC000 if mode in ("grey", "colour") else 0xD000
            self.assertEqual(prg.data_limit(key), end - start)
            with self.assertRaises(ValueError):
                prg.build_prg(bytes(prg.data_limit(key) + 1), 7, crunch_mode=mode)

    def test_export_files(self):
        frames = video_like("grey", 10)
        data, _ = cruncher.crunch(frames, "grey")
        with tempfile.TemporaryDirectory() as d:
            files = export.export(data, np.stack(frames), 9, d, "grey test", title="t",
                                  crunch_mode="grey", end_mode=1)
            src = files.player_asm.read_text()
            self.assertIn("MODE       = 2", src)
            self.assertIn("END_MODE   = 1", src)
            self.assertNotRegex(src, r"@[A-Z_]+@")
            self.assertIn("ACX cruncher", files.data_asm.read_text())
            with self.assertRaises(export.ExportError):          # data does not match
                export.export(data, np.stack(frames[:-1]), 9, d, "x", crunch_mode="grey")


@unittest.skipUnless(acme_path(), "ACME not installed")
class AcxAcmeTest(unittest.TestCase):
    def test_prebuilt_players_are_up_to_date(self):
        r = subprocess.run(["python3", str(ROOT / "tools" / "build_player.py"), "--check"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_acme_builds_the_same_prg(self):
        for mode in cruncher.MODES:
            frames = video_like(mode, 12)
            data, _ = cruncher.crunch(frames, mode)
            for fps, end_mode in ((3, 0), (12, 1), (25, 0)):
                with tempfile.TemporaryDirectory() as d:
                    files = export.export(data, np.stack(frames), fps, d, "t",
                                          crunch_mode=mode, end_mode=end_mode)
                    ours = files.prg.read_bytes()
                    files.prg.unlink()
                    r = subprocess.run([acme_path(), files.player_asm.name], cwd=d,
                                       capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual(files.prg.read_bytes(), ours, (mode, fps, end_mode))


@unittest.skipUnless(have_module("py65"), "py65 not installed")
class AcxEmulatorTest(unittest.TestCase):
    def test_all_modes_play_correctly(self):
        from c64emu import run_acx
        for mode in cruncher.MODES:
            frames = video_like(mode, 14)
            data, _ = cruncher.crunch(frames, mode)
            r = run_acx(prg.build_prg(data, 10, crunch_mode=mode), 150)
            exp = expected_screens(frames, mode)
            self.assertGreater(len(r.shown), len(exp), mode)      # it loops
            self.assertEqual(r.shown[:len(exp)], exp, mode)
            self.assertEqual(r.shown[len(exp)], exp[0], mode)     # ... from the start
            self.assertEqual(r.visible_changed_midframe, 0, mode)
            # 10 fps = one frame every 5 interrupts; a held frame stays 10
            ticks = [1] * len(frames)
            gaps = np.diff(r.switches[:len(exp)]).tolist()
            self.assertTrue(set(gaps) <= {5, 10}, (mode, gaps))
            self.assertEqual(r.d011 & 0x20, 0x20 if mode in ("grey", "colour") else 0)

    def test_question_yes_and_no(self):
        from c64emu import run_acx
        frames = video_like("colour", 4)
        data, _ = cruncher.crunch(frames, "colour")
        p = prg.build_prg(data, 25, crunch_mode="colour", end_mode=1)
        r = run_acx(p, 400, key="y")
        self.assertGreaterEqual(r.question_at, 0)
        self.assertEqual(r.question_text, bytes([0x10, 0x0C, 0x01, 0x19, 0x20, 0x01, 0x07, 0x01,
                                                 0x09, 0x0E, 0x3F, 0x20, 0x28, 0x19, 0x2F,
                                                 0x0E, 0x29]))           # PLAY AGAIN? (Y/N)
        self.assertEqual(len(r.shown), len(expected_screens(frames, "colour")))
        self.assertTrue(r.restarted)
        r = run_acx(p, 400, key="n")
        self.assertTrue(r.reset)
        r = run_acx(p, 120)                          # nobody answers: it waits
        self.assertFalse(r.restarted or r.reset)
        self.assertEqual(r.dd00 & 3, 3)              # VIC bank 0 for the text


if __name__ == "__main__":
    unittest.main()
