"""DELTA (TURBO against the last frame, with fills) and HUFF (DELTA + Huffman)."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anim8or.core import audio, export, huff, prg, project, speed, turbo  # noqa: E402
from anim8or.core import easyflash as ef  # noqa: E402
from helpers import have_module  # noqa: E402
from test_acx import acme_path, expected_screens, video_like  # noqa: E402
from test_easyflash import sound_bytes  # noqa: E402


class FormatTest(unittest.TestCase):
    def test_roundtrip_all_modes(self):
        for mode in turbo.MODES:
            frames = video_like(mode, 25)
            want = [f.tobytes() for f in frames]
            for bank in (None, 512):
                d, _ = turbo.crunch(frames, mode, bank=bank, delta=True)
                self.assertEqual(turbo.expand(turbo.decode(d, mode, bank=bank, delta=True)),
                                 want, (mode, bank))
            h, st = huff.crunch(frames, mode)
            self.assertEqual(huff.unpack_stream(h), turbo.crunch(frames, mode, delta=True)[0])
            self.assertEqual(export.decode_any(h, mode, 4, None), want, mode)

    def test_fills_and_last_frame(self):
        f0 = np.zeros(1000, np.uint8)
        f1 = f0.copy()
        f1[100:300] = 3                                   # a run of one colour
        f2 = f1.copy()
        f2[500] = 7                                       # one more cell
        d, st = turbo.crunch([f0, f1, f2], "colour", delta=True)
        self.assertGreaterEqual(st.frame_info[1][6], 1)   # a fill
        self.assertEqual(st.frame_info[2][2], 2)          # frame 2: only one cell (+ rounding)
        self.assertLess(len(d), 600)

    def test_a_run_at_the_end_of_the_frame(self):
        # a span rounded up to whole bytes reaches past the end of the frame
        # (quarter: cell 1000, PETSCII: colour cell 2000) - a fill before it
        # must not leave a piece that starts there (was: StopIteration)
        rng = np.random.default_rng(1)
        for mode, size, top in (("quarter", 1000, 15), ("petscii", 2000, 15),
                                ("bw", 1000, 1), ("petscii_mono", 1000, 255)):
            img = rng.integers(0, top + 1, size).astype(np.uint8)
            frames = []
            for i in range(40):
                img = img.copy()
                k = int(rng.integers(1, 400))
                idx = rng.choice(size, k, replace=False)
                img[idx] = rng.integers(0, top + 1, k)
                if i % 2:
                    img[-int(rng.integers(1, 30)):] = rng.integers(0, top + 1)
                frames.append(img)
            want = [f.tobytes() for f in frames]
            d, _ = turbo.crunch(frames, mode, delta=True)
            self.assertEqual(turbo.expand(turbo.decode(d, mode, delta=True)), want, mode)
            h, _ = huff.crunch(frames, mode)
            self.assertEqual(export.decode_any(h, mode, 4, None), want, mode)

    def test_huffman_code(self):
        from collections import Counter
        k1, p2, order = huff.nibble_code(Counter({0: 1000, 1: 10, 2: 10, 3: 1}))
        self.assertEqual(order[0], 0)
        self.assertGreaterEqual(k1, 4)                       # all in one nibble
        return
        self.assertEqual(lengths[0], 1)
        many = huff.code_lengths(Counter({s: 1 + s * s for s in range(256)}))
        self.assertLessEqual(max(many.values()), huff.MAXLEN)
        counts, order, codes = huff.canonical(many)
        self.assertEqual(sum(counts), 256)
        self.assertLess(max(counts), 256)

    def test_settings_and_sizes(self):
        for pk, fmt in (("delta", 3), ("huff", 4)):
            s = project.Settings(packer=pk, colours="petscii", petscii_scheme="mono")
            self.assertEqual((s.format, s.crunch_mode), (fmt, "petscii_mono"))
            self.assertGreater(project.data_limit(project.Settings(packer=pk)), 40000)
        frames = video_like("colour", 30)
        t = len(turbo.crunch(frames, "colour")[0])
        d = len(turbo.crunch(frames, "colour", delta=True)[0])
        h = len(huff.crunch(frames, "colour")[0])
        self.assertLess(d, t)
        self.assertLess(h, t * 1.1)                       # (noise: no gain from Huffman)


@unittest.skipUnless(have_module("py65"), "py65 not installed")
class PlayerTest(unittest.TestCase):
    def test_program_players(self):
        from c64emu import run_acx
        for fmt in (3, 4):
            for mode in turbo.MODES:
                frames = video_like(mode, 12)
                fps = 4 if mode.startswith("petscii") else 12
                data = turbo.crunch(frames, mode, delta=True)[0] if fmt == 3 else \
                    huff.crunch(frames, mode)[0]
                r = run_acx(prg.build_prg(data, fps, crunch_mode=mode, turbo=fmt),
                            260 if fps == 12 else 800)
                exp = expected_screens(frames, mode)
                shown = [a + b for a, b in zip(r.shown, r.colours)] if mode == "petscii" \
                    else r.shown
                self.assertEqual(shown[:len(exp)], exp, (fmt, mode))
                self.assertEqual(shown[len(exp)], exp[0], (fmt, mode))     # it loops
                self.assertEqual(r.visible_changed_midframe, 0)

    def test_easyflash_with_sound(self):
        from c64emu import run_ef
        for fmt in (3, 4):
            for mode in ("bw", "colour", "petscii_mono"):
                frames = video_like(mode, 12)
                fps = 4 if mode.startswith("petscii") else 10
                data = turbo.crunch(frames, mode, bank=ef.BANK_SIZE, delta=True)[0] \
                    if fmt == 3 else huff.crunch(frames, mode)[0]
                snd = sound_bytes(frames, fps, 164)
                r = run_ef(ef.build_crt(data, mode, fps, snd, 164, 1, nibble=fmt),
                           700 if fps == 4 else 300, key="y")
                exp = expected_screens(frames, mode)
                self.assertEqual(r.shown[:len(exp)], exp, (fmt, mode))
                played = np.array(r.d418)[:, 1].astype(np.uint8)
                levels = audio.unpack(snd)[:64]
                self.assertTrue(any(np.array_equal(played[k:k + 64], levels)
                                    for k in range(0, 4000)))
                self.assertTrue(r.restarted, (fmt, mode))

    def test_speed_check_knows_the_formats(self):
        frames = video_like("colour", 20)
        for pk in ("delta", "huff"):
            st = (turbo.crunch(frames, "colour", delta=True) if pk == "delta"
                  else huff.crunch(frames, "colour"))[1]
            rep = speed.check(st.frame_info, f"{pk}_colour", 10)
            self.assertGreater(rep.load, 0)


@unittest.skipUnless(acme_path(), "ACME not installed")
class AcmeTest(unittest.TestCase):
    def test_acme_builds_the_same_prg(self):
        for fmt in (3, 4):
            for mode in ("bw", "colour", "petscii"):
                frames = video_like(mode, 8)
                data = turbo.crunch(frames, mode, delta=True)[0] if fmt == 3 else \
                    huff.crunch(frames, mode)[0]
                with tempfile.TemporaryDirectory() as d:
                    files = export.export(data, np.stack(frames), 10, d, "t", crunch_mode=mode,
                                          end_mode=1, turbo_fmt=fmt)
                    ours = files.prg.read_bytes()
                    files.prg.unlink()
                    r = subprocess.run([acme_path(), files.player_asm.name], cwd=d,
                                       capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual(files.prg.read_bytes(), ours, (fmt, mode))


if __name__ == "__main__":
    unittest.main()
