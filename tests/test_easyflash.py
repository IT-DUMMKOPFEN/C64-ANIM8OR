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


def sound_bytes(frames, fps, period, seed=4):
    n = audio.samples_for_ticks(len(frames), fps, period)
    rng = np.random.default_rng(seed)
    return audio.pack(rng.integers(0, 16, n).astype(np.uint8))


class StreamTest(unittest.TestCase):
    def test_sound_stream_roundtrip_and_order(self):
        for mode in ("bw", "colour"):
            frames = video_like(mode, 30)
            snd = sound_bytes(frames, 10, 164)
            st = ef.sound_stream(frames, mode, 10, snd, 164)
            dec, s2, order = ef.decode_sound_stream(st.data, mode)
            self.assertEqual(cruncher.expand(dec), [f.tobytes() for f in frames])
            self.assertEqual(s2, snd)
            # sound first (the ring is filled), then frame 0, START, ..., END
            k = order.index(ef.REC_FRAME)
            self.assertTrue(all(t == ef.REC_AUDIO for t in order[:k]))
            self.assertEqual(order[k + 1], ef.REC_START)
            self.assertEqual(order[-1], ef.REC_END)
            prefill = sum(1 for t in order[:k]) * 512
            self.assertLessEqual(prefill, ef.LEAD_SAMPLES + 512)

    def test_crunch_frames_matches_crunch(self):
        frames = video_like("quarter", 25)
        a = cruncher.crunch_frames(frames, "quarter")
        prev = None
        out = []
        for data, ticks in a:
            f, t, used = cruncher.decode_frame(data, prev, "quarter")
            self.assertEqual(used, len(data))
            out += [f] * t
            prev = f
        self.assertEqual(out, [f.tobytes() for f in frames])

    def test_4bit_and_pack(self):
        x = np.sin(np.linspace(0, 40, 5001))
        lv = audio.to_4bit(x)
        self.assertEqual((lv.min(), lv.max()), (0, 15))
        self.assertTrue(np.array_equal(audio.unpack(audio.pack(lv))[:5001], lv))
        self.assertEqual(audio.samples_for_ticks(10, 10, 123), 7991)

    def test_estimate(self):
        frames = video_like("bw", 40)
        snd = sound_bytes(frames, 8, 246)
        st = ef.sound_stream(frames, "bw", 8, snd, 246)
        est = ef.estimate_size(st.video_bytes, st.frames, st.ticks, 8, 246)
        self.assertLess(abs(est - len(st.data)), 64)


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
            if period:
                snd = sound_bytes(frames, 10, period)
                data = ef.sound_stream(frames, mode, 10, snd, period).data
            else:
                snd = None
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
            gaps = np.diff([i for c, i in r.switches[:len(exp)]]).tolist()
            self.assertTrue(set(gaps) <= {5, 10}, (mode, gaps))
            self.assertEqual(r.nmis, 0)

    def test_sound_plays_every_sample_in_time(self):
        from c64emu import run_ef
        mode, fps, period = "colour", 8, 164
        frames = video_like(mode, 20)
        snd = sound_bytes(frames, fps, period)
        st = ef.sound_stream(frames, mode, fps, snd, period)
        r = run_ef(ef.build_crt(st.data, mode, fps, True, period, 1), 400, key="n")
        self.assertEqual(r.shown[:len(expected_screens(frames, mode))],
                         expected_screens(frames, mode))
        w = np.array(r.d418)
        nmi = w[(w[:, 0] > r.switches[0][0] - 40000)]
        played = nmi[:, 1].astype(np.uint8)
        levels = audio.unpack(snd)
        i = int(np.argmax([np.array_equal(played[k:k + 64], levels[:64]) for k in range(0, 4000)]))
        n = len(levels) - 2
        self.assertTrue(np.array_equal(played[i:i + n], levels[:n]))
        # one sample every `period` cycles
        d = np.diff(nmi[i:i + n, 0])
        self.assertLess(abs(d.mean() - period), 1.0)
        # picture and sound: frame f is shown when its sample index plays
        tick = audio.tick_cycles(fps)
        cyc0 = nmi[i, 0]
        starts = np.cumsum([0] + [t for _, t in cruncher.crunch_frames(frames, mode)])
        off = [((c - cyc0) - t * tick) / 19656 for (c, _), t in zip(r.switches, starts)]
        self.assertLess(np.median(off), 1.0)              # in step (< 1 video frame)
        self.assertLess(max(off), 5.0)                    # noise frames are late ...
        self.assertGreaterEqual(sum(o < 1.0 for o in off), 0.7 * len(off))   # ... and catch up
        # the end: the question, N switches the cartridge off and resets
        self.assertGreaterEqual(r.question_at, 0)
        self.assertTrue(r.reset and r.cart_off)

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_project_with_video_sound(self):
        from anim8or.core import project, video
        clip = video.load(str(DATA / "clip_16x9.mp4"))
        s = project.Settings(fps=8, packer="acx", target="easyflash", sound="4k")
        r = project.convert(clip, s)
        if clip.has_audio:
            self.assertGreater(r.sound_bytes, 0)
        else:
            self.assertEqual(r.sound_note, "The file has no sound.")
        self.assertEqual(r.limit, ef.DATA_LIMIT)


if __name__ == "__main__":
    unittest.main()
