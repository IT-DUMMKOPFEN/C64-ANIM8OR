"""The disk version: D64 writer, disk players, export, speed check, settings."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anim8or.core import d64, disk, export, prg, project, speed, video
from test_acx import video_like

CLIP = Path(__file__).resolve().parent / "data" / "clip_sound.mp4"


def directory(img: bytes) -> list[tuple[str, int, int, int]]:
    """(name, type, track, sector) of the files on the disk."""
    out = []
    t, s = 18, 1
    while t:
        b = img[d64.offset(t, s):d64.offset(t, s) + 256]
        for e in range(0, 256, 32):
            if b[e + 2]:
                name = b[e + 5:e + 21].rstrip(b"\xa0").decode("ascii")
                out.append((name, b[e + 2], b[e + 3], b[e + 4]))
        t, s = b[0], b[1]
    return out


class D64Test(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(d64.IMAGE_SIZE, 174848)
        self.assertEqual(d64.FREE_BLOCKS, 664)
        self.assertEqual(d64.offset(18, 0), 357 * 256)

    def test_files_read_back(self):
        rng = np.random.default_rng(1)
        player = bytes([1, 8]) + bytes(rng.integers(0, 256, 4000, dtype=np.uint8))
        data = bytes(rng.integers(0, 256, 60000, dtype=np.uint8))
        img, placed = d64.build(player, data, "TEST")
        self.assertEqual(len(img), d64.IMAGE_SIZE)
        files = directory(img)
        self.assertEqual([f[0] for f in files], ["ANIM8OR", "ANIM8OR DATA"])
        self.assertTrue(all(f[1] == 0x82 for f in files))         # PRG, closed
        self.assertEqual(d64.read_file(img, files[0][2], files[0][3]), player)
        self.assertEqual(d64.read_file(img, placed.track, placed.sector), data)
        self.assertEqual((files[1][2], files[1][3]), (placed.track, placed.sector))
        self.assertEqual(placed.track, 1)                          # the data from track 1

    def test_bam_counts_the_used_blocks(self):
        data = bytes(range(256)) * 100
        img, placed = d64.build(bytes([1, 8, 0]), data, "TEST")
        bam = img[d64.offset(18, 0):d64.offset(18, 0) + 256]
        free = sum(bam[4 + 4 * (t - 1)] for t in range(1, 36) if t != 18)
        self.assertEqual(free, d64.FREE_BLOCKS - 1 - placed.blocks)
        self.assertEqual(bam[0x90:0x94], b"TEST")

    def test_full_disk(self):
        cap = d64.capacity(1)
        img, placed = d64.build(bytes([1, 8, 0]), bytes(cap), "FULL")
        self.assertEqual(d64.read_file(img, placed.track, placed.sector), bytes(cap))
        with self.assertRaises(d64.DiskFull):
            d64.build(bytes([1, 8, 0]), bytes(cap + 1), "FULL")


class PlayerTest(unittest.TestCase):
    def test_disk_players_exist(self):
        for mode in ("bw", "quarter"):
            for fmt in (0, 2, 3):
                code, meta = prg._player_by_key(disk.player_key(mode, fmt))
                t = meta["disk_patch"]
                self.assertLess(t["ring_lo"], t["ring_hi"])
                self.assertEqual(t["ring_hi"], 0xCF)
                self.assertGreater(t["ring_hi"] - t["ring_lo"], 100)    # >25 KB buffer

    def test_no_disk_player_for_colour_or_huff(self):
        for mode, fmt in (("colour", 0), ("petscii", 2), ("bw", 4), ("bw", 1)):
            with self.assertRaises(disk.DiskError):
                disk.player_key(mode, fmt)

    def test_patched_values(self):
        frames = video_like("bw", 20)
        from anim8or.core import cruncher
        data, st = cruncher.crunch(frames, "bw")
        img, player, values = disk.build(data, 12, "bw", 0, 1, st.frame_info, "T")
        code, meta = prg._player_by_key("disk_acx_bw")
        t = meta["disk_patch"]
        body = player[2:]
        self.assertEqual(body[t["first_t"]], values["first_t"])
        self.assertEqual(body[t["first_s"]], values["first_s"])
        self.assertEqual(body[t["needpages"]], values["needpages"])
        self.assertEqual(body[t["prefill"]], values["prefill"])
        files = directory(img)
        self.assertEqual(d64.read_file(img, files[0][2], files[0][3]), player)
        self.assertEqual(d64.read_file(img, values["first_t"], values["first_s"]), data)


class SettingsTest(unittest.TestCase):
    def test_rules(self):
        for pk in project.DISK_PACKERS:
            for q in project.QUALITIES:
                project.Settings(target="d64", packer=pk, quality=q)
        for bad in (dict(packer="nibble"), dict(packer="huff"),
                    dict(packer="acx", colours="grey"), dict(packer="acx", colours="petscii"),
                    dict(packer="acx", sound="8k")):
            with self.assertRaises(ValueError, msg=bad):
                project.Settings(target="d64", **bad)

    def test_limit_is_the_disk(self):
        s = project.Settings(target="d64", packer="acx")
        self.assertGreater(project.data_limit(s), 160_000)
        self.assertEqual(project.data_limit(s), disk.capacity("bw", 0))


@unittest.skipUnless(CLIP.exists(), "test clip missing")
class ExportTest(unittest.TestCase):
    def setUp(self):
        self.clip = video.load(str(CLIP))
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_export_all_kinds(self):
        for pk, q in (("acx", "full"), ("turbo", "quarter"), ("delta", "full"),
                      ("delta", "quarter")):
            s = project.Settings(target="d64", packer=pk, quality=q, fps=10)
            r = project.convert(self.clip, s)
            self.assertTrue(r.fits)
            f = export.export_d64(r.data, r.bits, s.fps, self.dir, f"t_{pk}_{q}", "Test",
                                  s.crunch_mode, s.format, 1, r.stats.frame_info)
            for p in f.all():
                self.assertTrue(p.exists(), p)
            img = f.d64.read_bytes()
            files = directory(img)
            self.assertEqual(d64.read_file(img, files[0][2], files[0][3]), f.prg.read_bytes())
            self.assertEqual(d64.read_file(img, files[1][2], files[1][3]), r.data)
            self.assertEqual(f.data_bin.read_bytes(), r.data)
            if shutil.which("acme"):
                ref = f.prg.read_bytes()
                subprocess.run(["acme", f.player_asm.name], cwd=self.dir, check=True,
                               capture_output=True)
                self.assertEqual(f.prg.read_bytes(), ref, (pk, q))     # same program

    def test_too_large(self):
        s = project.Settings(target="d64", packer="acx", fps=10)
        r = project.convert(self.clip, s)
        with self.assertRaises(export.ExportError):
            export.export_d64(r.data * 2000, r.bits, s.fps, self.dir, "big", "Big",
                              "bw", 0, 0, r.stats.frame_info * 2000)


class SpeedTest(unittest.TestCase):
    def test_the_loader_limits_the_rate(self):
        # 100 frames of 300 bytes: 10 fps = 3 KB/s is too much for the disk,
        # 2 fps = 600 B/s is fine
        info = [(1, 10, 100, 300, 300, 0, 0, 300)] * 100
        for fps, ok in ((2, True), (10, False)):
            rep = disk.speed_check(info, "bw", 2, fps)
            self.assertEqual(rep.ok, ok, fps)
        self.assertIn("disk", disk.speed_check(info, "bw", 2, 10).text())

    def test_the_prefill_covers_a_short_burst(self):
        info = [(1, 10, 100, 300, 300, 0, 0, 300)] * 15 + \
               [(1, 1, 8, 20, 20, 0, 0, 20)] * 100
        self.assertTrue(disk.speed_check(info, "bw", 2, 10).ok)

    def test_same_as_without_disk_when_small(self):
        info = [(1, 2, 16, 30, 30, 0, 0, 40)] * 50
        a = speed.check(info, "turbo_bw", 10)
        b = disk.speed_check(info, "bw", 2, 10)
        self.assertTrue(a.ok and b.ok)


if __name__ == "__main__":
    unittest.main()
