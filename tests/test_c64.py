"""The exported program: ACME equivalence and a run on an emulated 6502."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import ROOT, acme_path, have_module, random_frames, rect_frames

from anim8or.core import decoder, export, packer, prg


def rows(f):
    return [bytes(r) for r in np.asarray(f, np.uint8)]


def packed(frames):
    data, _ = packer.pack(rows(f) for f in frames)
    bits = np.stack([np.asarray(f, np.uint8) for f in frames])
    return data, bits


class PrgTest(unittest.TestCase):
    def test_layout(self):
        data, _ = packed(rect_frames())
        p = prg.build_prg(data, 6)
        self.assertEqual(p[:2], b"\x01\x08")
        self.assertEqual(len(p), 2 + (0x1000 - 0x0801) + len(data))
        self.assertEqual(p[2 + 0x1000 - 0x0801:], data)

    def test_too_large(self):
        with self.assertRaises(ValueError):
            prg.build_prg(bytes(packer.DATA_LIMIT + 1), 6)

    def test_export_files(self):
        data, bits = packed(rect_frames())
        with tempfile.TemporaryDirectory() as d:
            files = export.export(data, bits, 7, d, "My anim!", title="test")
            self.assertEqual([p.name for p in files.all()],
                             ["My_anim_data.asm", "My_anim_player.asm", "My_anim.prg"])
            txt = files.data_asm.read_text()
            self.assertIn("!byte $fa,$fd,$8e", txt)
            src = files.player_asm.read_text()
            self.assertIn('!source "My_anim_data.asm"', src)
            self.assertIn('!to "My_anim.prg", cbm', src)
            self.assertNotRegex(src, r"@[A-Z_]+@")

    def test_export_checks_data(self):
        data, bits = packed(rect_frames())
        bad = bits.copy()
        bad[0, 0, 0] ^= 1
        with tempfile.TemporaryDirectory() as d, self.assertRaises(export.ExportError):
            export.export(data, bad, 5, d, "x")


@unittest.skipUnless(acme_path(), "ACME not installed")
class AcmeTest(unittest.TestCase):
    def test_prebuilt_player_is_up_to_date(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_player.py"), "--check"],
                           capture_output=True, text=True, env={"ACME": acme_path(), "PATH": ""})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_acme_builds_the_same_prg_for_every_fps(self):
        data, bits = packed(random_frames(12))
        with tempfile.TemporaryDirectory() as d:
            for fps in range(3, 26):
                files = export.export(data, bits, fps, d, f"t{fps}")
                app_prg = files.prg.read_bytes()
                files.prg.unlink()
                r = subprocess.run([acme_path(), files.player_asm.name], cwd=d,
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertEqual(files.prg.read_bytes(), app_prg, f"fps {fps}")


@unittest.skipUnless(have_module("py65"), "py65 not installed")
class EmulatorTest(unittest.TestCase):
    def _play(self, frames, fps, irqs):
        import c64emu
        data, bits = packed(frames)
        res = c64emu.run(prg.build_prg(data, fps), irqs)
        decoded = decoder.decode(data)
        return res, decoded

    def test_plays_frames_in_order_with_correct_timing(self):
        frames = rect_frames() + random_frames(6, seed=5)
        fps = 5
        res, decoded = self._play(frames, fps, 400)
        self.assertEqual(res.visible_changed_midframe, 0)
        self.assertEqual(res.border, 0)
        self.assertEqual(res.background, 0)
        self.assertEqual(set(res.colour_ram), {1})
        expect = [bytes(0xA0 if v else 0x20 for v in f) for f, _ in decoded]
        self.assertGreater(len(res.shown), len(expect))               # looped at least once
        for k, scr in enumerate(res.shown):
            self.assertEqual(scr, expect[k % len(expect)], f"frame {k}")
        for k in range(len(res.switches) - 1):
            ticks = 1 + decoded[k % len(decoded)][1]
            want = ticks * 50 / fps
            self.assertLessEqual(abs(res.switches[k + 1] - res.switches[k] - want), 1.01, k)


if __name__ == "__main__":
    unittest.main()
