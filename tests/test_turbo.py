"""TURBO: the fast byte format (format, players on the emulated 6502, EasyFlash)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anim8or.core import easyflash as ef
from anim8or.core import audio, prg, project, speed, turbo
from c64emu import run_acx, run_ef
from test_acx import expected_screens, video_like
from test_easyflash import sound_bytes


class FormatTest(unittest.TestCase):
    def test_roundtrip_all_modes(self):
        for mode in turbo.MODES:
            frames = video_like(mode, 30)
            for bank in (None, 512):                      # tiny banks: many bank codes
                data, st = turbo.crunch(frames, mode, bank=bank)
                self.assertEqual(turbo.expand(turbo.decode(data, mode, bank=bank)),
                                 [f.tobytes() for f in frames], (mode, bank))
                self.assertEqual(data[-1], 0)            # END
            if mode == "bw":
                self.assertIn(turbo.S_BANK, data)

    def test_only_changes_against_the_frame_before_last(self):
        f0 = np.zeros(1000, np.uint8)
        f1 = f0.copy(); f1[10] = 1
        f2 = f1.copy(); f2[500] = 1
        data, st = turbo.crunch([f0, f1, f2], "bw")
        # frames 0 and 1 are complete, frame 2 differs from frame 0 in two cells
        self.assertEqual(st.frame_info[2][2], 8 + 8)        # two spans of 8 cells
        self.assertEqual(st.frame_info[2][1], 2)
        self.assertEqual(len(data), sum(fi[7] for fi in st.frame_info) + 1)

    def test_settings(self):
        s = project.Settings(packer="turbo", colours="colour")
        self.assertEqual(s.crunch_mode, "colour")
        project.Settings(packer="turbo", quality="quarter")
        s = project.Settings(packer="turbo", colours="petscii", petscii_scheme="mono")
        self.assertEqual(s.crunch_mode, "petscii_mono")
        self.assertGreater(project.data_limit(project.Settings(packer="turbo")), 45000)


class PlayerTest(unittest.TestCase):
    def test_program_players_at_25_fps(self):
        for mode in turbo.MODES:
            frames = video_like(mode, 24)
            fps = 6 if mode == "petscii" else 25          # (2000 cells of pure noise)
            data, st = turbo.crunch(frames, mode)
            r = run_acx(prg.build_prg(data, fps, crunch_mode=mode, turbo=True),
                        130 if fps == 25 else 450)
            exp = expected_screens(frames, mode)
            shown = [a + b for a, b in zip(r.shown, r.colours)] if mode == "petscii" \
                else r.shown
            self.assertEqual(shown[:len(exp)], exp, mode)
            self.assertEqual(shown[len(exp)], exp[0], mode)              # it loops
            self.assertEqual(r.visible_changed_midframe, 0, mode)
            # (first two frames are complete; afterwards on time)
            late = turbo_late(r.switches[:len(exp)], st.frame_info, fps)
            self.assertLessEqual(max(late), 1, (mode, late))
            self.assertEqual(late[-1], 0, (mode, late))
            rep = speed.check(st.frame_info, "turbo_" + mode, fps)
            self.assertTrue(rep.ok, (mode, rep))

    def test_easyflash_with_sound(self):
        for mode in ("bw", "colour"):
            frames = video_like(mode, 20)
            fps, period = 25, audio.RATES["8k"]
            data, st = turbo.crunch(frames, mode, bank=ef.BANK_SIZE)
            snd = sound_bytes(frames, fps, period)
            r = run_ef(ef.build_crt(data, mode, fps, snd, period, 1, nibble=2), 150, key="y")
            exp = expected_screens(frames, mode)
            self.assertEqual(r.shown[:len(exp)], exp, mode)
            self.assertEqual(r.visible_changed_midframe, 0)
            played = np.array(r.d418)[:, 1].astype(np.uint8)
            levels = audio.unpack(snd)[:64]
            self.assertTrue(any(np.array_equal(played[k:k + 64], levels)
                                for k in range(0, 4000)))
            self.assertGreaterEqual(r.question_at, 0)
            self.assertTrue(r.restarted)


def turbo_late(irqs, frame_info, fps):
    t, out = 0, []
    for irq, f in zip(irqs, frame_info):
        out.append(irq - irqs[0] - int(np.ceil(t * 50 / fps - 1e-9)))
        t += f[0]
    return out


if __name__ == "__main__":
    unittest.main()
