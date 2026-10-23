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
                                    geometry_mode, otsu_threshold, quarter_points,
                                    quarter_symbols, to_grey)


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


class QuarterTest(unittest.TestCase):
    """Quality "quarter blocks": data format version 4."""

    def test_screen_codes(self):
        codes = packer.QUARTER_SCREEN_CODES
        self.assertEqual(sorted(codes), sorted([255, 254, 252, 251, 225, 226, 236, 160,
                                                127, 126, 124, 123, 96, 97, 98, 108]))
        # the reversed character is the complement: symbols s and 15 - s differ by $80
        # (except empty $60 / full $a0)
        for sym in range(1, 15):
            self.assertEqual(codes[sym] ^ 0x80, codes[15 - sym], sym)
        self.assertEqual(codes[0], 0x60)
        self.assertEqual(codes[15], 0xA0)
        self.assertEqual(codes[1 | 4], 0x61)               # left half
        self.assertEqual(codes[4 | 8], 0x62)               # lower half

    def test_symbols_and_points(self):
        rng = np.random.default_rng(5)
        pts = (rng.random((3, 50, 80)) > 0.5).astype(np.uint8)
        sym = quarter_symbols(pts)
        self.assertEqual(sym.shape, (3, 25, 40))
        self.assertTrue(np.array_equal(quarter_points(sym), pts))
        one = np.zeros((50, 80), np.uint8)
        one[0, 1] = 1                                        # upper right of cell 0
        one[3, 2] = 1                                        # lower left of cell (1, 1)
        s = quarter_symbols(one)
        self.assertEqual(int(s[0, 0]), 2)
        self.assertEqual(int(s[1, 1]), 4)

    def test_help_example_row(self):
        """The row example in the help page."""
        row = bytes([0] * 12 + [8] + [15] * 6 + [4] + [0] * 20)
        self.assertEqual(packer.row_nibbles_quarter(row), [0xC, 8, 0xF, 5, 4, 0, 0xE, 5])

    def test_row_tables(self):
        cases = [
            ([0] * 40, [0xF, 0xA]),
            ([15] * 40, [0, 0xF, 0xF, 9]),
            ([3] * 40, [0] + [3] * 40),
            ([1] + [0] * 39, [0, 1, 0, 0xF, 8]),
            ([0] * 14 + [15] * 26, [0xE, 0, 0xF, 0xE, 0xB]),
            ([0] * 39 + [9], [0xF, 9, 9]),
        ]
        for row, nib in cases:
            self.assertEqual(packer.row_nibbles_quarter(bytes(row)), nib, row)

    def test_roundtrip(self):
        rng = np.random.default_rng(9)
        frames = []
        for k in range(50):
            if k % 4 == 0:
                f = rng.integers(0, 16, (25, 40)).astype(np.uint8)
            elif k % 4 == 1:
                f = np.zeros((25, 40), np.uint8)
                f[4:12, 5:30] = 15
                f[12, 5:30] = 12
                f[4:12, 30] = 5
            elif k % 4 == 2:
                f = np.roll(frames[-1], 2, axis=0)
            else:
                f = frames[-1]
            frames.append(f)
        data, st = packer.pack((rows(f) for f in frames), quarter=True)
        out = decoder.expand(decoder.decode(data, quarter=True))
        self.assertEqual(out, [f.tobytes() for f in frames])
        self.assertGreater(st.hold_frames, 0)
        self.assertGreater(st.copy_rows + st.same_rows + st.rep_rows, 0)

    def test_value_checks(self):
        with self.assertRaises(ValueError):
            packer.pack([[bytes([2] * 40)] * 25])                 # 2 is not 0/1
        with self.assertRaises(ValueError):
            packer.pack([[bytes([16] * 40)] * 25], quarter=True)

    def test_convert_quarter(self):
        with tempfile.TemporaryDirectory() as d:
            p = make_gif(Path(d) / "a.gif", rect_frames(), [200, 200, 200, 200])
            clip = video.load(str(p))
            full = project.convert(clip, project.Settings(fps=5))
            q = project.convert(clip, project.Settings(fps=5, quality="quarter"))
            self.assertTrue(q.quarter)
            self.assertEqual(q.bits.shape, (4, 50, 80))
            # a C64-sized GIF: every cell becomes empty or full, the picture stays the same
            self.assertTrue(np.array_equal(q.bits, full.bits.repeat(2, 1).repeat(2, 2)))
            self.assertTrue(np.array_equal(quarter_symbols(q.bits), full.bits * 15))
            out = decoder.expand(decoder.decode(q.data, quarter=True))
            self.assertEqual(out, [f.tobytes() for f in quarter_symbols(q.bits)])

    def test_fit_quarter(self):
        with tempfile.TemporaryDirectory() as d:
            rng = np.random.default_rng(11)
            frames = [(rng.random((50, 80)) > 0.5).astype(np.uint8) for _ in range(40)]
            p = make_gif(Path(d) / "q.gif", frames, [100] * len(frames))
            clip = video.load(str(p))
            self.assertEqual(clip.geometry, "scaled")
            s = project.Settings(fps=10, quality="quarter", adj=Adjustments(auto_threshold=False))
            r = project.convert(clip, s)
            self.assertTrue(np.array_equal(r.bits, np.stack(frames)))
            limit = r.size // 2
            short = project.fit_by_shortening(clip, s, limit)
            self.assertEqual(short.quality, "quarter")
            self.assertLessEqual(project.convert(clip, short).size, limit)
            full = project.convert(clip, project.Settings(fps=10, adj=s.adj))
            self.assertGreater(r.size, 2 * full.size)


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
        cells, fine, preview = fit_to_c64(img)
        self.assertEqual(cells.shape, (25, 40, 3))
        self.assertEqual(fine.shape, (50, 80, 3))
        self.assertEqual(int(cells.max()), 0)
        self.assertEqual(int(fine.max()), 0)
        self.assertEqual(preview.size, (192, 144))

    def test_native_is_one_to_one(self):
        a = np.zeros((25, 33), np.uint8)
        a[3, 4] = 255
        cells, fine, _ = fit_to_c64(Image.fromarray(a, "L"))
        self.assertEqual(int(cells[3, 4 + 3, 0]), 255)      # centred: (40-33)//2 = 3
        # quarter blocks: every pixel becomes 2 x 2 equal points
        self.assertTrue(np.array_equal(fine, cells.repeat(2, 0).repeat(2, 1)))

    def test_fine_points_are_finer(self):
        img = Image.new("RGB", (320, 240), (0, 0, 0))
        img.paste((255, 255, 255), (0, 0, 4, 4))            # the upper left 1/80 x 1/50
        cells, fine, _ = fit_to_c64(img)
        self.assertGreater(int(fine[0, 0, 0]), 128)
        self.assertLess(int(cells[0, 0, 0]), 128)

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
