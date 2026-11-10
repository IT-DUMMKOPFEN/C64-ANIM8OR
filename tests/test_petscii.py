"""PETSCII in 2 colours with shading, the border colour and the presets."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anim8or.core import petscii, prg, project  # noqa: E402

LIGHT_BLUE, BLUE = 14, 6


def gradient() -> np.ndarray:
    """(200, 320, 3): dark on the left, bright on the right."""
    x = np.linspace(0, 255, 320, dtype=np.float32)
    return np.repeat(np.repeat(x[None, :, None], 200, 0), 3, 2)


class ShadeTest(unittest.TestCase):
    def test_grey_levels_become_denser_characters(self):
        ch, co = petscii.convert_frame(gradient(), None, 0, "all", "shade", LIGHT_BLUE, BLUE)
        self.assertTrue((co == LIGHT_BLUE).all())            # one character colour
        dots = petscii.glyphs(False).sum(1)[ch]               # dots per cell (0..64)
        cols = dots.mean(0)                                   # per column, left to right
        self.assertLess(cols[:4].mean(), 8)                   # dark: (nearly) empty
        self.assertGreater(cols[-4:].mean(), 56)              # bright: (nearly) full
        self.assertGreater(np.corrcoef(np.arange(40), cols)[0, 1], 0.95)
        mid = dots[:, 16:24]                                  # half bright: in between,
        self.assertTrue(((mid > 12) & (mid < 52)).mean() > 0.6)   # not black or white

    def test_dark_characters_on_light(self):
        ch, _ = petscii.convert_frame(gradient(), None, 0, "all", "shade", 0, 1)
        dots = petscii.glyphs(False).sum(1)[ch].mean(0)
        self.assertGreater(dots[:4].mean(), 56)               # black characters where dark
        self.assertLess(dots[-4:].mean(), 8)

    def test_text_sets(self):
        for cs in petscii.CHARSETS:
            ch, _ = petscii.convert_frame(gradient(), None, 0, cs, "shade", LIGHT_BLUE, BLUE)
            self.assertTrue(np.isin(ch, petscii.allowed(cs)).all(), cs)

    def test_stability_keeps_characters(self):
        rng = np.random.default_rng(3)
        img = gradient()
        a = petscii.convert_frame(img, None, 0, "all", "shade", LIGHT_BLUE, BLUE)
        noisy = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.float32)
        b0 = petscii.convert_frame(noisy, None, 0, "all", "shade", LIGHT_BLUE, BLUE)
        b8 = petscii.convert_frame(noisy, a, 8, "all", "shade", LIGHT_BLUE, BLUE)
        self.assertGreater((b8[0] == a[0]).mean(), (b0[0] == a[0]).mean())


class RomSetTest(unittest.TestCase):
    def test_every_choice_with_either_set(self):
        img = gradient()
        for cs in petscii.CHARSETS:
            for rom in petscii.ROMS:
                lower = rom == "lower"
                codes = petscii.allowed(cs, lower)
                for scheme in ("colour", "shade"):
                    ch, _ = petscii.convert_frame(img, None, 0, cs, scheme, LIGHT_BLUE, BLUE,
                                                  rom)
                    self.assertTrue(np.isin(ch, codes).all(), (cs, rom, scheme))

    def test_text_codes_per_set(self):
        # upper case set: 65-90 are graphics; lower case set: they are A-Z
        self.assertNotIn(65, petscii.allowed("chars", False))
        self.assertIn(65, petscii.allowed("chars", True))
        self.assertEqual(petscii.allowed("all", True).size, 256)
        # "full": in the lower case set A-Z (65-90) count as text
        self.assertEqual(petscii.penalty("full", True)[65], 1.0)
        self.assertGreater(petscii.penalty("full", False)[65], 1.0)

    def test_the_sets_look_different(self):
        rng = np.random.default_rng(5)
        img = np.repeat(np.repeat(rng.integers(0, 256, (25, 40, 1)), 8, 0), 8, 1)
        img = np.repeat(img, 3, 2).astype(np.float32)
        img += rng.normal(0, 40, img.shape).astype(np.float32)
        a, _ = petscii.convert_frame(np.clip(img, 0, 255), None, 0, "all", "shade", 1, 0,
                                     "upper")
        b, _ = petscii.convert_frame(np.clip(img, 0, 255), None, 0, "all", "shade", 1, 0,
                                     "lower")
        self.assertGreater((a != b).mean(), 0.05)

    def test_automatic_is_as_before(self):
        self.assertTrue(petscii.lower_set("text"))
        self.assertFalse(petscii.lower_set("all"))
        self.assertTrue(petscii.lower_set("all", "lower"))
        self.assertFalse(petscii.lower_set("chars", "upper"))
        s = project.Settings(packer="acx", colours="petscii", petscii_set="all",
                             petscii_rom="lower")
        self.assertTrue(s.look["lower"])
        with self.assertRaises(ValueError):
            project.Settings(packer="acx", colours="petscii", petscii_rom="x")


class SettingsTest(unittest.TestCase):
    def test_shade_uses_the_one_colour_player(self):
        s = project.Settings(packer="turbo", colours="petscii", petscii_scheme="shade",
                             fg=LIGHT_BLUE, bg=BLUE)
        self.assertEqual(s.crunch_mode, "petscii_mono")
        self.assertEqual(s.border_colour, LIGHT_BLUE)          # like the characters
        self.assertEqual(s.look["border"], LIGHT_BLUE)
        s2 = project.Settings(packer="acx", colours="petscii", petscii_scheme="colour", bg=BLUE)
        self.assertEqual(s2.border_colour, BLUE)               # 16 colours: the background
        s3 = project.Settings(packer="acx", colours="petscii", petscii_scheme="shade", border=2)
        self.assertEqual(s3.border_colour, 2)
        with self.assertRaises(ValueError):
            project.Settings(packer="acx", colours="petscii", border=16)

    def test_the_player_gets_the_border(self):
        look = {"lower": False, "fg": LIGHT_BLUE, "bg": BLUE, "border": 9}
        frames = np.zeros((2, 1000), np.uint8)
        from anim8or.core import turbo
        data, _ = turbo.crunch(frames, "petscii_mono")
        p = prg.build_prg(data, 10, crunch_mode="petscii_mono", turbo=2, look=look)
        _, meta = prg._player_by_key(prg.player_key(False, "petscii_mono", 2))
        t = meta["look_patch"]
        body = p[2:]
        self.assertEqual(body[t["bdcol"]], 9)
        self.assertEqual(body[t["bgcol"]], BLUE)
        self.assertEqual(body[t["fgcol"]], LIGHT_BLUE)


if __name__ == "__main__":
    unittest.main()
