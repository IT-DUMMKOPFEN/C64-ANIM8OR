"""Packer, decoder, image processing and import."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from helpers import DATA, have_module, make_gif, random_frames, rect_frames

from anim8or.core import decoder, packer, project, video
from anim8or.core.imageproc import (Adjustments, apply_colour, crop_box_4_3, fit_to_c64,
                                    geometry_mode, otsu_threshold, to_grey)


def rows(f):
    return [bytes(r) for r in np.asarray(f, np.uint8)]


class PackerTest(unittest.TestCase):
    def test_help_example_bytes(self):
        """The 4-frame example in the help page must be exactly what the packer makes."""
        data, stats = packer.pack(rows(f) for f in rect_frames())
        expected = bytes.fromhex("fafd8e19e0fd3fafd8fffb9e29dfd3fb9fffe02fe000")
        self.assertEqual(data, expected)
        self.assertEqual(stats.hold_frames, 2)

    def test_roundtrip_random(self):
        frames = random_frames(60)
        data, _ = packer.pack(rows(f) for f in frames)
        out = decoder.expand(decoder.decode(data))
        self.assertEqual(out, [np.asarray(f, np.uint8).tobytes() for f in frames])

    def test_row_tables(self):
        for runs, nib in [([40], [0xF, 0xA]), ([0, 40], [0, 0xF, 9]),
                          ([15, 10, 15], [0xE, 1, 9, 0xE, 0]),
                          ([2, 3, 1, 4, 10, 6, 14], [2, 2, 0, 3, 9, 5, 0xD]),
                          ([13, 27], [0xD, 0xE, 0xC]), ([14, 26], [0xE, 0, 0xE, 0xB])]:
            row = b"".join(bytes([i % 2]) * n for i, n in enumerate(runs))
            self.assertEqual(packer.row_runs(row), runs)
            self.assertEqual(packer.row_nibbles(row), nib)

    def test_long_hold_is_split(self):
        f = rect_frames()[0]
        data, st = packer.pack(rows(f) for _ in range(300))
        decoded = decoder.decode(data)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0][1], 299)
        self.assertEqual(st.hold_cmds, 2)                 # 255 + 44

    def test_size_if_finished_and_fit(self):
        frames = random_frames(40, seed=3)
        p = packer.Packer()
        for f in frames:
            p.add_frame(rows(f))
            predicted = p.size_if_finished()
            q = packer.Packer()
            q.nibbles = bytearray(p.nibbles)
            q._pending_hold = p._pending_hold
            self.assertEqual(predicted, len(q.finish()))
        total = len(packer.pack(rows(f) for f in frames)[0])
        n = packer.max_frames_that_fit((rows(f) for f in frames), limit=total // 2)
        self.assertTrue(0 < n < 40)
        self.assertLessEqual(len(packer.pack(rows(f) for f in frames[:n])[0]), total // 2)
        self.assertGreater(len(packer.pack(rows(f) for f in frames[:n + 1])[0]), total // 2)

    def test_asm_lines(self):
        txt = packer.data_to_asm(bytes(range(45)))
        lines = txt.strip().split("\n")
        self.assertEqual(len(lines), 3)
        for line in lines:
            self.assertTrue(line.startswith("!byte "))
            self.assertFalse(line.endswith(","))
            self.assertLessEqual(len(line[6:].split(",")), 20)


class ImageTest(unittest.TestCase):
    def test_crop_box(self):
        self.assertEqual(crop_box_4_3(1920, 1080), (240, 0, 1680, 1080))
        self.assertEqual(crop_box_4_3(640, 480), (0, 0, 640, 480))
        self.assertEqual(crop_box_4_3(1080, 1920), (0, 555, 1080, 1365))

    def test_geometry(self):
        self.assertEqual(geometry_mode(40, 25), "native")
        self.assertEqual(geometry_mode(33, 25), "native")
        self.assertEqual(geometry_mode(320, 200), "scaled")
        self.assertEqual(geometry_mode(1920, 1080), "crop")

    def test_crop_removes_sides(self):
        img = Image.new("RGB", (1920, 1080), (255, 255, 255))
        img.paste((0, 0, 0), (240, 0, 1680, 1080))         # black centre 4:3
        cells, preview = fit_to_c64(img)
        self.assertEqual(cells.shape, (25, 40, 3))
        self.assertEqual(int(cells.max()), 0)
        self.assertEqual(preview.size, (192, 144))

    def test_native_is_one_to_one(self):
        a = np.zeros((25, 33), np.uint8)
        a[3, 4] = 255
        cells, _ = fit_to_c64(Image.fromarray(a, "L"))
        self.assertEqual(int(cells[3, 4 + 3, 0]), 255)      # centred: (40-33)//2 = 3

    def test_otsu(self):
        g = np.concatenate([np.full(500, 30.0), np.full(500, 200.0)])
        t = otsu_threshold(g)
        self.assertTrue(30 < t <= 200)

    def test_neutral_and_invert(self):
        rgb = np.array([[[10, 200, 30]]], np.uint8)
        self.assertTrue(np.allclose(apply_colour(rgb, Adjustments()), rgb))
        g = to_grey(rgb, Adjustments())
        gi = to_grey(rgb, Adjustments(invert=True))
        self.assertAlmostEqual(float(g[0, 0] + gi[0, 0]), 255.0)

    def test_brightness_and_gamma_order(self):
        rgb = np.full((1, 1, 3), 100, np.uint8)
        self.assertGreater(apply_colour(rgb, Adjustments(brightness=50))[0, 0, 0], 100)
        self.assertGreater(apply_colour(rgb, Adjustments(gamma=2.0))[0, 0, 0], 100)
        self.assertLess(apply_colour(rgb, Adjustments(contrast=50))[0, 0, 0], 100)


class ImportTest(unittest.TestCase):
    def test_gif_timing_and_sampling(self):
        with tempfile.TemporaryDirectory() as d:
            p = make_gif(Path(d) / "a.gif", rect_frames(), [200, 200, 200, 200])
            clip = video.load(str(p))
            self.assertEqual(clip.geometry, "native")
            self.assertAlmostEqual(clip.duration, 0.8)
            # Pillow stores the three identical frames as one frame of 600 ms
            self.assertEqual(clip.kept_frames, 2)
            self.assertEqual(list(clip.sample(5, 0, clip.duration)), [0, 1, 1, 1])
            self.assertEqual(list(clip.sample(10, 0, clip.duration)), [0, 0, 1, 1, 1, 1, 1, 1])
            self.assertEqual(list(clip.sample(5, 0.2, 0.6)), [1, 1])
            res = project.convert(clip, project.Settings(fps=5))
            self.assertEqual(res.frames, 4)
            self.assertTrue(np.array_equal(res.bits, np.stack(rect_frames())))
            expected = packer.pack(rows(f) for f in rect_frames())[0]
            self.assertEqual(res.data, expected)

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_mp4_centre_crop(self):
        clip = video.load(str(DATA / "clip_16x9.mp4"))
        self.assertEqual((clip.width, clip.height), (640, 360))
        self.assertEqual(clip.geometry, "crop")
        self.assertTrue(2.9 < clip.duration < 3.2)
        res = project.convert(clip, project.Settings(
            fps=10, adj=Adjustments(auto_threshold=False, threshold=128)))
        self.assertEqual(res.frames, math.ceil(clip.duration * 10 - 1e-6))
        bits = res.bits
        # the white side bars are outside the 4:3 centre -> never visible
        self.assertEqual(int(bits[:, :, 0].sum()), 0)
        self.assertEqual(int(bits[:, :, -1].sum()), 0)
        # the white square is there and moves to the right
        first = np.argwhere(bits[2])[:, 1].mean()
        last = np.argwhere(bits[-2])[:, 1].mean()
        self.assertGreater(last, first + 10)


class FitTest(unittest.TestCase):
    def test_fit_functions(self):
        with tempfile.TemporaryDirectory() as d:
            frames = random_frames(200, seed=7)
            p = make_gif(Path(d) / "n.gif", frames, [100] * len(frames))
            clip = video.load(str(p))
            s = project.Settings(fps=10, adj=Adjustments(auto_threshold=False))
            full = project.convert(clip, s).size
            limit = full // 3
            short = project.fit_by_shortening(clip, s, limit)
            self.assertIsNotNone(short)
            self.assertLess(short.end, clip.duration)
            self.assertLessEqual(project.convert(clip, short).size, limit)
            longer = short.copy()
            longer.end = short.end + 1 / short.fps
            self.assertGreater(project.convert(clip, longer).size, limit)
            at5 = s.copy()
            at5.fps = 5
            limit = (project.convert(clip, at5).size + full) // 2
            low = project.fit_by_lower_fps(clip, s, limit)
            self.assertIsNotNone(low)
            self.assertLess(low.fps, 10)
            self.assertLessEqual(project.convert(clip, low).size, limit)
            higher = low.copy()
            higher.fps = low.fps + 1
            self.assertGreater(project.convert(clip, higher).size, limit)


if __name__ == "__main__":
    unittest.main()
