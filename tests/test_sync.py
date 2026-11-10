"""Sound and picture together: the frame rate is lowered when the C64 is too slow;
the conversion reports its progress."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import DATA, have_module  # noqa: E402

from anim8or.core import project, video  # noqa: E402


@unittest.skipUnless(have_module("av"), "PyAV not installed")
class SyncTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip = video.load(str(DATA / "clip_sound.mp4"))
        if not cls.clip.has_audio:
            raise unittest.SkipTest("test clip without sound")

    def test_too_slow_with_sound_gets_a_lower_frame_rate(self):
        s = project.Settings(fps=25, packer="acx", colours="petscii", target="easyflash",
                             sound="8k")
        self.assertFalse(project.in_sync(project.convert(self.clip, s)))
        r = project.convert_in_sync(self.clip, s)
        self.assertLess(r.settings.fps, 25)
        self.assertEqual(r.fps_asked, 25)
        self.assertTrue(project.in_sync(r))
        self.assertIsNotNone(r.sound)
        self.assertEqual(s.fps, 25)                       # the settings stay as asked

    def test_fast_enough_stays(self):
        s = project.Settings(fps=10, packer="delta", colours="bw", target="easyflash",
                             sound="8k")
        r = project.convert_in_sync(self.clip, s)
        self.assertEqual((r.settings.fps, r.fps_asked), (10, 0))

    def test_without_sound_nothing_changes(self):
        s = project.Settings(fps=25, packer="acx", colours="petscii", target="easyflash")
        r = project.convert_in_sync(self.clip, s)
        self.assertEqual((r.settings.fps, r.fps_asked), (25, 0))

    def test_progress(self):
        for colours, packer in (("petscii", "turbo"), ("bw", "acx"), ("bw", "nibble")):
            seen = []
            s = project.Settings(fps=8, packer=packer, colours=colours, stability=3.0)
            project.convert(self.clip, s, progress=seen.append)
            self.assertGreater(len(seen), 3, colours)
            self.assertTrue(all(b >= a - 1e-9 for a, b in zip(seen, seen[1:])), colours)
            self.assertAlmostEqual(seen[-1], 1.0, places=6)
            self.assertGreaterEqual(min(seen), 0.0)


if __name__ == "__main__":
    unittest.main()
