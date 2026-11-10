"""The sound: preparation (filters, compression, gate), 4 bit, preview, SID model."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anim8or.core import audio, cruncher  # noqa: E402
from anim8or.core import easyflash as ef  # noqa: E402
from test_acx import video_like  # noqa: E402
from test_easyflash import sound_bytes  # noqa: E402

RATE = audio.CPU_HZ / 123


def tone(f, amp, seconds=1.0):
    t = np.arange(int(RATE * seconds)) / RATE
    return amp * np.sin(2 * np.pi * f * t)


class ProcessTest(unittest.TestCase):
    def test_silence_is_exactly_level_8(self):
        x = np.concatenate([tone(440, 0.8), np.zeros(4000), tone(440, 0.8)])
        lv = audio.to_4bit(audio.process(x, 123))
        self.assertTrue((lv[len(lv) // 2 - 1000:len(lv) // 2 + 1000] == 8).all())
        self.assertEqual(audio.to_4bit(np.zeros(10)).tolist(), [8] * 10)

    def test_gate_mutes_quiet_noise_in_pauses(self):
        rng = np.random.default_rng(1)
        x = np.concatenate([tone(440, 0.8), rng.normal(0, 0.002, 8000), tone(440, 0.8)])
        on = audio.to_4bit(audio.process(x, 123, audio.SoundFx(gate=True)))
        off = audio.to_4bit(audio.process(x, 123, audio.SoundFx(gate=False, compress=100)))
        mid = slice(len(x) // 2 - 2000, len(x) // 2 + 2000)
        self.assertTrue((on[mid] == 8).all())
        self.assertFalse((off[mid] == 8).all())

    def test_compression_lifts_quiet_passages(self):
        x = np.concatenate([tone(440, 0.9), tone(440, 0.05)])
        half = len(x) // 2
        for comp, more in ((0, False), (100, True)):
            y = audio.process(x, 123, audio.SoundFx(compress=comp, gate=False))
            quiet = np.sqrt(np.mean(y[half + 1000:] ** 2)) / np.sqrt(np.mean(y[:half] ** 2))
            if more:
                self.assertGreater(quiet, 0.3)
            else:
                self.assertLess(quiet, 0.1)

    def test_highpass_and_noise_reduction(self):
        rng = np.random.default_rng(2)
        hum = tone(40, 0.5) + tone(1000, 0.5)
        y = audio.process(hum, 123, audio.SoundFx(highpass=250, compress=0, treble_db=0,
                                                   gate=False))
        spec = np.abs(np.fft.rfft(y))
        f = np.fft.rfftfreq(y.size, 1 / RATE)
        self.assertLess(spec[np.abs(f - 40) < 3].max(), 0.1 * spec[np.abs(f - 1000) < 3].max())
        x = tone(500, 0.5, 2) * (np.arange(int(RATE * 2)) < RATE) + rng.normal(0, 0.05, int(RATE * 2))
        plain = audio.process(x, 123, audio.SoundFx(compress=0, treble_db=0, gate=False,
                                                    highpass=0, normalize=False))
        clean = audio.process(x, 123, audio.SoundFx(denoise=80, compress=0, treble_db=0,
                                                    gate=False, highpass=0, normalize=False))
        tail = slice(int(RATE * 1.3), int(RATE * 1.9))                  # only noise here
        self.assertLess(np.std(clean[tail]), 0.5 * np.std(plain[tail]))

    def test_preview(self):
        lv = audio.to_4bit(audio.process(tone(440, 0.8), 123))
        for sid in ("6581", "8580"):
            y = audio.preview(lv, 123, sid)
            self.assertAlmostEqual(len(y) / 44100, len(lv) / RATE, places=2)
            self.assertGreater(np.std(y), 0.1)
        self.assertEqual(audio.wav_bytes(y)[:4], b"RIFF")
        with self.assertRaises(ValueError):
            audio.SoundFx(highpass=77)


class SidModelTest(unittest.TestCase):
    def test_digi_fix_only_on_the_8580(self):
        from c64emu import run_ef
        frames = video_like("bw", 6)
        snd = sound_bytes(frames, 8, 164)
        data, _ = cruncher.crunch(frames, "bw")
        crt = ef.build_crt(data, "bw", 8, snd, 164, 1)
        for sid, fix in (("6581", False), ("8580", True)):
            r = run_ef(crt, 60, sid=sid)
            self.assertEqual(0x49 in r.d404, fix, sid)
            played = np.array(r.d418)[:, 1].astype(np.uint8)
            levels = audio.unpack(snd)[:64]
            self.assertTrue(any(np.array_equal(played[k:k + 64], levels)
                                for k in range(0, 4000)), sid)


if __name__ == "__main__":
    unittest.main()
