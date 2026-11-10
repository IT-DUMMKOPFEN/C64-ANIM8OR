"""The EasyFlash cartridge: stream, .crt image, ACME, emulated C64 with sound."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import DATA, acme_path, have_module
from test_acx import SYMTAB, expected_screens, video_like

from anim8or.core import audio, cruncher, easyflash as ef, export


def lateness(irqs, frames, mode, fps):
    """Video frames each shown frame is behind its tick."""
    _, st = cruncher.crunch(frames, mode)
    t, out = 0, []
    for irq, f in zip(irqs, st.frame_info):
        out.append(irq - irqs[0] - int(np.ceil(t * 50 / fps - 1e-9)))
        t += f[0]
    return out


def sound_bytes(frames, fps, period, seed=4):
    n = audio.samples_for_ticks(len(frames), fps, period)
    rng = np.random.default_rng(seed)
    return audio.pack(rng.integers(0, 16, n).astype(np.uint8))


class LayoutTest(unittest.TestCase):
    def test_sound_after_the_picture(self):
        video = bytes(range(256)) * 70                        # 17920 bytes: 2 banks
        snd = bytes([0x12]) * 1000
        lay = ef.layout(video, snd)
        self.assertEqual(lay.sound_bank, 3)
        self.assertEqual(lay.data[2 * ef.BANK_SIZE:2 * ef.BANK_SIZE + 1000], snd)
        # the sound is padded with silence to whole pages: 1024 bytes
        self.assertEqual((lay.end_bank, lay.end_hi), (3, 0x84))
        self.assertEqual(ef.total_size(len(video), len(snd)), 2 * ef.BANK_SIZE + 1000)
        self.assertEqual(ef.layout(video, None).data, video)

    def test_4bit_and_pack(self):
        x = np.sin(np.linspace(0, 40, 5001))
        lv = audio.to_4bit(x)
        self.assertEqual((lv.min(), lv.max()), (0, 15))
        self.assertTrue(np.array_equal(audio.unpack(audio.pack(lv))[:5001], lv))
        self.assertEqual(audio.samples_for_ticks(10, 10, 123), 7991)

    def test_speed_check(self):
        from anim8or.core import speed
        frames = video_like("colour", 30)
        _, st = cruncher.crunch(frames, "colour")
        self.assertEqual(len(st.frame_info), st.frames)
        easy = speed.check(st.frame_info, "colour", 4, None)
        hard = speed.check(st.frame_info, "colour", 25, audio.RATES["8k"])
        self.assertTrue(easy.ok)
        self.assertFalse(hard.ok)
        self.assertIn("too slow", hard.text())


class CrtTest(unittest.TestCase):
    def test_layout(self):
        frames = video_like("grey", 10)
        data, _ = cruncher.crunch(frames, "grey")
        crt = ef.build_crt(data, "grey", 9, title="Hello world")
        self.assertEqual(crt[:16], b"C64 CARTRIDGE   ")
        self.assertEqual(crt[0x20:0x2B], b"HELLO WORLD")
        chips = ef.read_crt(crt)
        self.assertEqual(sorted(chips), [(0, 0x8000), (0, 0xA000), (1, 0x8000), (1, 0xA000)])
        self.assertEqual(chips[(1, 0x8000)][:len(data)], data)
        # reset vector in bank 0 ROMH points into the start code at $e000
        romh = chips[(0, 0xA000)]
        self.assertEqual(romh[0x1FFD], 0xE0)
        with self.assertRaises(ef.EasyFlashError):
            ef.build_crt(bytes(ef.DATA_LIMIT + 1), "bw", 9)

    def test_full_cartridge(self):
        data = bytes(np.random.default_rng(1).integers(0, 256, ef.DATA_LIMIT, dtype=np.uint8))
        crt = ef.build_crt(data, "bw", 8)
        chips = ef.read_crt(crt)
        self.assertEqual(len(chips), 128)
        self.assertEqual(chips[(63, 0xA000)], data[-0x2000:])


@unittest.skipUnless(acme_path(), "ACME not installed")
class CrtAcmeTest(unittest.TestCase):
    def build(self, files) -> bytes:
        files.crt.unlink()
        r = subprocess.run(["sh", files.build_sh.name], cwd=files.crt.parent,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return files.crt.read_bytes()

    def test_acme_builds_the_same_crt(self):
        for mode, period in (("bw", None), ("colour", 164), ("quarter", 123)):
            frames = video_like(mode, 12)
            snd = sound_bytes(frames, 10, period) if period else None
            data, _ = cruncher.crunch(frames, mode)
            bits = np.stack(frames).reshape(-1, 25, 40)
            with tempfile.TemporaryDirectory() as d:
                files = export.export_easyflash(data, bits, 10, d, "t", "Test", mode,
                                                False, period, snd, 1)
                ours = files.crt.read_bytes()
                self.assertEqual(self.build(files), ours, mode)

    def test_large_cartridge_in_parts(self):
        rng = np.random.default_rng(3)
        frames = [rng.integers(0, 16, 1000).astype(np.uint8) for _ in range(250)]
        data, _ = cruncher.crunch(frames, "colour")
        self.assertGreater(len(data), 4 * ef.BANK_SIZE)
        with tempfile.TemporaryDirectory() as d:
            files = export.export_easyflash(data, np.stack(frames).reshape(-1, 25, 40), 8, d,
                                            "big", "Big", "colour", False, None, None, 1)
            self.assertIn("parts", files.cart_asm.read_text())
            ours = files.crt.read_bytes()
            self.assertEqual(self.build(files), ours)


@unittest.skipUnless(have_module("py65"), "py65 not installed")
class CrtEmulatorTest(unittest.TestCase):
    def test_boot_and_play_without_sound(self):
        from c64emu import run_ef
        for mode in ("bw", "colour"):
            frames = video_like(mode, 10)
            data, _ = cruncher.crunch(frames, mode)
            r = run_ef(ef.build_crt(data, mode, 10, end_mode=0), 140)
            exp = expected_screens(frames, mode)
            self.assertEqual(r.shown[:len(exp)], exp, mode)
            self.assertEqual(r.shown[len(exp)], exp[0], mode)       # loops
            late = lateness([i for c, i in r.switches[:len(exp)]], frames, mode, 10)
            self.assertLessEqual(max(late), 3, (mode, late))      # noise frames: a bit late
            self.assertLessEqual(late[-1], 1, (mode, late))       # ... and caught up
            self.assertEqual(r.nmis, 0)

    def test_sound_plays_every_sample_in_time(self):
        from c64emu import run_ef
        mode, fps, period = "bw", 8, 164                 # light enough for 6 kHz sound
        frames = video_like(mode, 20)
        snd = sound_bytes(frames, fps, period)
        data, _ = cruncher.crunch(frames, mode)
        r = run_ef(ef.build_crt(data, mode, fps, snd, period, 1), 400, key="n")
        self.assertEqual(r.shown[:len(expected_screens(frames, mode))],
                         expected_screens(frames, mode))
        w = np.array(r.d418)
        nmi = w[w[:, 0] > r.switches[0][0] - 40000]
        played = nmi[:, 1].astype(np.uint8)
        levels = audio.unpack(snd)
        i = int(np.argmax([np.array_equal(played[k:k + 64], levels[:64]) for k in range(0, 4000)]))
        n = len(levels) - 2
        self.assertTrue(np.array_equal(played[i:i + n], levels[:n]))     # every sample
        d = np.diff(nmi[i:i + n, 0])
        self.assertLess(abs(d.mean() - period), 1.0)                     # in time
        tick = audio.tick_cycles(fps)
        cyc0 = nmi[i, 0]
        _, st = cruncher.crunch(frames, mode)
        starts = np.cumsum([0] + [f[0] for f in st.frame_info])
        off = [((c - cyc0) - t * tick) / 19656 for (c, _), t in zip(r.switches, starts)]
        self.assertLess(np.median(off), 1.0)                             # picture with it
        self.assertGreaterEqual(r.question_at, 0)
        self.assertTrue(r.reset and r.cart_off)

    def test_sound_never_stutters_when_the_picture_is_too_slow(self):
        from c64emu import run_ef
        rng = np.random.default_rng(9)
        frames = [rng.integers(0, 16, 1000).astype(np.uint8) for _ in range(12)]
        snd = sound_bytes(frames, 25, 123)
        data, _ = cruncher.crunch(frames, "colour")          # noise at 25 fps + 8 kHz
        r = run_ef(ef.build_crt(data, "colour", 25, snd, 123, 1), 80)
        w = np.array(r.d418)
        played = w[w[:, 0] > r.switches[0][0] - 40000][:, 1].astype(np.uint8)
        levels = audio.unpack(snd)
        i = int(np.argmax([np.array_equal(played[k:k + 64], levels[:64]) for k in range(0, 4000)]))
        n = min(len(played) - i, len(levels)) - 2
        self.assertGreaterEqual(n, len(levels) - 4)                     # the whole sound
        self.assertTrue(np.array_equal(played[i:i + n], levels[:n]))

    def test_petscii_with_sound(self):
        from c64emu import run_ef
        mode, fps, period = "petscii", 3, 246
        frames = video_like(mode, 8)
        snd = sound_bytes(frames, fps, period)
        data, _ = cruncher.crunch(frames, mode)
        r = run_ef(ef.build_crt(data, mode, fps, snd, period, 1), 600, key="y")
        exp = expected_screens(frames, mode)
        shown = [a + b for a, b in zip(r.shown, r.colours)]
        self.assertEqual(shown[:len(exp)], exp)                 # characters + colours
        self.assertEqual(r.visible_changed_midframe, 0)
        played = np.array(r.d418)[:, 1].astype(np.uint8)
        levels = audio.unpack(snd)[:64]
        self.assertTrue(any(np.array_equal(played[k:k + 64], levels)
                            for k in range(0, 4000)))
        self.assertGreaterEqual(r.question_at, 0)
        self.assertTrue(r.restarted)

    def test_nibble_packer_on_easyflash(self):
        from anim8or.core import packer
        from c64emu import run_ef
        for quarter, mode in ((False, "bw"), (True, "quarter")):
            frames = video_like(mode, 10)
            rows = [[bytes(r) for r in f.reshape(25, 40)] for f in frames]
            data, _ = packer.pack(rows, quarter=quarter)
            for snd in (None, sound_bytes(frames, 8, 246)):
                crt = ef.build_crt(data, "quarter" if quarter else "bw", 8, snd, 246, 1,
                                   nibble=True)
                r = run_ef(crt, 260, key="y")
                exp = expected_screens(frames, mode)
                self.assertEqual(r.shown[:len(exp)], exp, (mode, snd is None))
                self.assertGreaterEqual(r.question_at, 0, mode)
                self.assertTrue(r.restarted, mode)
                self.assertEqual(r.nmis > 0, snd is not None)

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_picture_and_sound_stay_together(self):
        # a still picture that flashes white with a beep at 1 s and 2 s: the
        # flash must come with the beep. PETSCII writes the colours of a new
        # frame in the interrupt - that took longer than a video frame, ticks
        # got lost and the picture fell 160 ms behind the sound.
        from c64emu import run_ef

        from anim8or.core import project, video
        clip = video.load(str(DATA / "sync_flash.mp4"))
        for packer, colours in (("turbo", "petscii"), ("delta", "bw")):
            s = project.Settings(fps=12, packer=packer, colours=colours,
                                 target="easyflash", sound="8k")
            r = project.convert(clip, s)
            with tempfile.TemporaryDirectory() as d:
                f = export.export_easyflash(r.data, r.bits, s.fps, d, "t",
                                            crunch_mode=s.crunch_mode, quarter=r.quarter,
                                            period=s.period, sound=r.sound, end_mode=1,
                                            nibble=s.format, look=s.look)
                e = run_ef(f.crt.read_bytes(), 140)
            if colours == "petscii":
                screens = [np.asarray(b).reshape(-1, 1000)[0].astype(np.uint8).tobytes()
                           for b in r.bits]
                flash = screens[13]                      # (1.08 s: in the first flash)
                self.assertNotEqual(flash, screens[5])
                seen = [c for (c, _), sh in zip(e.switches, e.shown) if sh == flash]
            else:                                        # all white
                seen = [c for (c, _), sh in zip(e.switches, e.shown)
                        if sh.count(0xA0) > 950]
            starts = [c for i, c in enumerate(seen) if i == 0 or c - seen[i - 1] > 300000]
            w = np.array(e.d418)
            loud = w[np.abs(w[:, 1].astype(int) - 8) >= 6, 0]
            beeps = [loud[0]] + [b for a, b in zip(loud[:-1], loud[1:]) if b - a > 300000]
            self.assertEqual(len(starts), 2, packer)
            for c in starts:
                off = min(abs(c - b) for b in beeps) / 985.248      # ms
                self.assertLess(off, 50, (packer, colours, off))

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_project_with_video_sound(self):
        from anim8or.core import project, video
        clip = video.load(str(DATA / "clip_16x9.mp4"))
        s = project.Settings(fps=8, packer="acx", target="easyflash", sound="4k")
        r = project.convert(clip, s)
        if clip.has_audio:
            self.assertGreater(r.sound_bytes, 0)
            self.assertGreater(r.size, len(r.data))
        else:
            self.assertEqual(r.sound_note, "The file has no sound.")
        self.assertEqual(r.limit, ef.DATA_LIMIT)


if __name__ == "__main__":
    unittest.main()
