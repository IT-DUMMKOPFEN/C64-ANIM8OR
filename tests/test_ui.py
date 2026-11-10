"""Smoke test of the user interface (runs without a screen) and screenshots.

Screenshots are written to $SCREENSHOT_DIR (default: tests/_screenshots).
"""

from __future__ import annotations

import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import DATA, have_module, make_gif, random_frames, rect_frames

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SHOTS = Path(os.environ.get("SCREENSHOT_DIR", Path(__file__).parent / "_screenshots"))


@unittest.skipUnless(have_module("PySide6"), "PySide6 not installed")
class UiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        cls.tmp_settings = tempfile.mkdtemp()
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls.tmp_settings)
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        SHOTS.mkdir(parents=True, exist_ok=True)

    def make_window(self):
        from anim8or.ui.main_window import MainWindow
        w = MainWindow(synchronous=True)
        w.set_target("prg")                      # the defaults, whatever was saved
        w.set_packer("nibble")
        w.set_colours("bw")
        w.set_quality("full")
        w.ask_cb.setChecked(False)
        w.steady_combo.setCurrentIndex(0)
        w.reset_fx()
        w.petset_combo.setCurrentIndex(0)
        w.petrom_combo.setCurrentIndex(0)
        w.petscheme_combo.setCurrentIndex(0)
        w.fg_combo.setCurrentIndex(5)
        w.bg_combo.setCurrentIndex(0)
        w.border_combo.setCurrentIndex(0)
        w.resize(1360, 860)
        w.show()
        self.app.processEvents()
        return w

    def shot(self, widget, name):
        self.app.processEvents()
        widget.grab().save(str(SHOTS / f"{name}.png"))

    def test_empty_window_both_themes(self):
        w = self.make_window()
        self.assertFalse(w.export_btn.isEnabled())
        w.apply_theme("day")
        self.shot(w, "01_empty_day")
        w.apply_theme("night")
        self.shot(w, "02_empty_night")
        w.close()

    def test_gif_workflow(self):
        w = self.make_window()
        with tempfile.TemporaryDirectory() as d:
            frames = rect_frames() + random_frames(30, seed=2)
            p = make_gif(Path(d) / "demo.gif", frames, [100] * len(frames))
            w.open_file(str(p))
            self.assertIsNotNone(w.result)
            self.assertEqual(w.result.frames,
                             math.ceil(len(frames) * 0.1 * w.fps_spin.value() - 1e-6))
            self.assertTrue(w.export_btn.isEnabled())
            self.assertIn("Fits", w.mem_state.text())
            # frame-rate warning from 12 fps on
            w.fps_spin.setValue(11)
            self.assertTrue(w.fps_warning.isHidden())
            w.fps_spin.setValue(12)
            self.assertFalse(w.fps_warning.isHidden())
            self.assertEqual(w.result.settings.fps, 12)
            w.fps_spin.setValue(6)
            # manual threshold and invert change the result
            before = w.result.bits.copy()
            old = w.result
            w.frame_slider.setValue(2)
            w.invert_cb.setChecked(True)
            # not playing: only the frame on screen is calculated (a preview) ...
            self.assertIs(w.result, old)
            self.assertTrue(w.apply_btn.isVisibleTo(w))
            self.assertFalse(w.export_btn.isEnabled())
            src = int(old.indices[2])
            self.assertTrue(np.array_equal(w._pending_frames[src][0], 1 - before[2]))
            self.assertIn("preview of this frame", w.c64_pane.info.text())
            w.frame_slider.setValue(3)                           # other frames too
            self.assertIn(int(old.indices[3]), w._pending_frames)
            # ... and "Apply to the whole film" calculates the film
            w.apply_image()
            self.assertTrue(np.array_equal(w.result.bits, 1 - before))
            self.assertFalse(w.apply_btn.isVisibleTo(w))
            self.assertTrue(w.export_btn.isEnabled())
            # while it plays, a change goes to the whole film at once
            w.play_timer.start(1000)
            w.invert_cb.setChecked(False)
            w.play_timer.stop()
            self.assertTrue(np.array_equal(w.result.bits, before))
            # a change of another setting takes the image changes along
            w.invert_cb.setChecked(True)
            w.fps_spin.setValue(5)
            self.assertIsNone(w._pending)
            self.assertTrue(w.result.settings.adj.invert)
            w.invert_cb.setChecked(False)
            w.apply_image()
            w.fps_spin.setValue(6)
            # export
            files = w.export_to(Path(d) / "out", "demo")
            for f in files.all():
                self.assertTrue(f.exists() and f.stat().st_size > 0, f)
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_mp4_preview_and_screenshots(self):
        w = self.make_window()
        w.open_file(str(DATA / "clip_16x9.mp4"))
        self.assertIsNotNone(w.result)
        self.assertEqual(w.clip.geometry, "crop")
        w.frame_slider.setValue(w.result.frames // 2)
        self.assertEqual(w.frame_pos, w.result.frames // 2)
        w.apply_theme("day")
        self.shot(w, "03_video_day")
        w.apply_theme("night")
        w.fps_spin.setValue(14)                      # shows the warning
        w.frame_slider.setValue(w.result.frames // 3)
        self.shot(w, "04_video_night_fps_warning")
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_quarter_blocks(self):
        from anim8or.core import decoder
        from anim8or.core.imageproc import quarter_symbols
        w = self.make_window()
        w.open_file(str(DATA / "clip_16x9.mp4"))
        full_size = w.result.size
        self.assertEqual(w.result.bits.shape[1:], (25, 40))
        w.set_quality("quarter")
        self.assertTrue(w.result.quarter)
        self.assertEqual(w.result.bits.shape[1:], (50, 80))
        self.assertGreater(w.result.size, full_size)
        self.assertIn("80 × 50", w.c64_pane.title.text())
        self.assertIn("quarter", w.mem_info.text())
        # the frame-rate warning comes earlier with quarter blocks
        w.fps_spin.setValue(9)
        self.assertTrue(w.fps_warning.isHidden())
        w.fps_spin.setValue(10)
        self.assertFalse(w.fps_warning.isHidden())
        self.assertIn("quarter blocks", w.fps_warning.text())
        w.set_quality("full")
        self.assertTrue(w.fps_warning.isHidden())
        w.set_quality("quarter")
        w.fps_spin.setValue(8)
        w.frame_slider.setValue(w.result.frames // 2)
        w.apply_theme("day")
        self.shot(w, "09_quarter_blocks_day")
        w.apply_theme("night")
        self.shot(w, "10_quarter_blocks_night")
        with tempfile.TemporaryDirectory() as d:
            files = w.export_to(Path(d), "q")
            data = files.prg.read_bytes()[2 + 0x1000 - 0x0801:]
            out = decoder.expand(decoder.decode(data, quarter=True))
            self.assertEqual(out, [f.tobytes() for f in quarter_symbols(w.result.bits)])
            self.assertIn("symtab", files.player_asm.read_text())
        w.set_quality("full")
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_cruncher_grey_and_colour(self):
        from anim8or.core import cruncher, prg
        w = self.make_window()
        w.set_packer("nibble")
        w.open_file(str(DATA / "clip_16x9.mp4"))
        nibble_size = w.result.size
        # grey and colour are not offered with the nibble packer
        self.assertFalse(w.colours_combo.model().item(1).isEnabled())
        self.assertFalse(w.ask_cb.isEnabled())
        w.set_packer("acx")
        self.assertEqual(w.result.settings.packer, "acx")
        self.assertLess(w.result.size, nibble_size)
        self.assertTrue(w.colours_combo.model().item(2).isEnabled())
        w.set_quality("quarter")
        w.set_colours("colour")                  # switches back to full blocks
        self.assertEqual(w.quality(), "full")
        self.assertFalse(w.quality_combo.model().item(1).isEnabled())
        self.assertEqual(w.result.settings.colours, "colour")
        self.assertIn("16 COLOURS", w.c64_pane.title.text())
        self.assertEqual(w.result.limit, prg.data_limit("acx_colour"))
        w.ask_cb.setChecked(True)
        w.frame_slider.setValue(w.result.frames // 2)
        w.apply_theme("day")
        self.shot(w, "11_colour_day")
        w.set_colours("grey")
        self.assertIn("levels", w.auto_cb.text())
        w.apply_theme("night")
        self.shot(w, "12_grey_night")
        with tempfile.TemporaryDirectory() as d:
            files = w.export_to(Path(d), "g")
            start = prg.data_start("acx_grey")
            data = files.prg.read_bytes()[2 + start - 0x0801:]
            out = cruncher.expand(cruncher.decode(data, "grey"))
            self.assertEqual(out, [f.tobytes() for f in w.result.cells])
            self.assertIn("END_MODE   = 1", files.player_asm.read_text())
        w.set_packer("nibble")                   # grey is not possible any more
        self.assertEqual(w.colours(), "bw")
        self.assertEqual(w.result.settings.packer, "nibble")
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_easyflash_cartridge(self):
        from anim8or.core import easyflash
        w = self.make_window()
        w.set_target("prg")
        w.set_packer("nibble")
        w.open_file(str(DATA / "clip_16x9.mp4"))
        self.assertFalse(w.sound_combo.isEnabled())
        w.set_target("easyflash")
        self.assertEqual(w.packer(), "nibble")                # both packers on the cartridge
        self.assertTrue(w.packer_combo.model().item(0).isEnabled())
        self.assertTrue(w.ask_cb.isEnabled())
        self.assertEqual(w.result.limit, easyflash.DATA_LIMIT)
        with tempfile.TemporaryDirectory() as d:
            files = w.export_to(Path(d), "nib")             # the nibble packer on EasyFlash
            self.assertEqual(files.crt.read_bytes()[:16], b"C64 CARTRIDGE   ")
        w.set_packer("acx")
        self.assertIn("CRT", w.export_btn.text())
        self.assertIn("EasyFlash", w.mem_info.text())
        w.set_colours("colour")
        w.frame_slider.setValue(w.result.frames // 2)
        self.shot(w, "13_easyflash")
        with tempfile.TemporaryDirectory() as d:
            files = w.export_to(Path(d), "cart")
            self.assertTrue(files.crt.exists() and files.cart_asm.exists()
                            and files.data_bin.exists() and files.build_sh.exists())
            self.assertEqual(files.crt.read_bytes()[:16], b"C64 CARTRIDGE   ")
        w.set_target("prg")
        self.assertEqual(w.sound(), "off")
        self.assertEqual(w.result.settings.target, "prg")
        w.close()

    def test_progress_text(self):
        import time
        from anim8or.ui.main_window import fmt_left
        w = self.make_window()
        w._calc_t0 = time.monotonic() - 10.0
        w._calc_progress(w._gen, 0.5)
        self.assertEqual(w.calc_bar.value(), 500)
        self.assertIn("50%", w.calc_bar.format())
        self.assertIn("about 10 s left", w.calc_bar.format())
        w._calc_progress(w._gen - 1, 0.9)               # an older calculation: ignored
        self.assertEqual(w.calc_bar.value(), 500)
        self.assertEqual(fmt_left(125), "2 min 05 s")
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_d64_disk(self):
        from anim8or.core import disk, project
        w = self.make_window()
        w.set_target("prg")
        w.set_packer("huff")
        w.open_file(str(DATA / "clip_16x9.mp4"))
        w.set_colours("colour")
        w.set_target("d64")                              # black/white, ACX/TURBO/DELTA
        self.assertEqual(w.colours(), "bw")
        self.assertEqual(w.packer(), "acx")
        pm = w.packer_combo.model()
        for i, k in enumerate(project.PACKERS):
            self.assertEqual(pm.item(i).isEnabled(), k in project.DISK_PACKERS, k)
        cm = w.colours_combo.model()
        self.assertFalse(cm.item(project.COLOUR_MODES.index("grey")).isEnabled())
        self.assertEqual(w.sound(), "off")
        self.assertIn("D64", w.export_btn.text())
        self.assertIn("disk", w.mem_info.text())
        self.assertEqual(w.result.limit, disk.capacity("bw", 0))
        self.assertTrue(w.fps_warning.text())               # the speed check with the loader
        w.set_packer("delta")
        w.set_quality("quarter")
        w.frame_slider.setValue(w.result.frames // 2)
        self.shot(w, "15_d64")
        with tempfile.TemporaryDirectory() as d:
            files = w.export_to(Path(d), "disk")
            self.assertEqual(len(files.d64.read_bytes()), 174848)
            self.assertTrue(files.player_asm.exists() and files.loader_drive.exists())
            self.assertIn("TARGET     = 2", files.player_asm.read_text())
        w.set_target("prg")
        self.assertEqual(w.result.settings.target, "prg")
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_petscii_and_flicker_filter(self):
        from anim8or.core import cruncher
        w = self.make_window()
        w.open_file(str(DATA / "clip_16x9.mp4"))
        self.assertFalse(w.stability_spin.isVisibleTo(w))
        w.set_packer("acx")
        w.set_colours("petscii")
        self.assertTrue(w.stability_spin.isVisibleTo(w))
        r = w.result
        self.assertEqual(r.settings.colours, "petscii")
        self.assertEqual(len(cruncher.decode(r.data, "petscii")[0][0]), 2000)
        w.frame_slider.setValue(r.frames // 2)
        self.shot(w, "14_petscii")
        size = r.size
        w.petset_combo.setCurrentIndex(2)                       # text + reversed
        w.petrom_combo.setCurrentIndex(1)                       # lower / upper case set
        w.petscheme_combo.setCurrentIndex(2)                    # one colour
        self.assertTrue(w.fg_combo.isVisibleTo(w))
        self.assertTrue(w.apply_btn.isVisibleTo(w))             # (a preview of this frame)
        w.apply_image()
        self.assertEqual(w.result.settings.crunch_mode, "petscii_mono")
        self.assertEqual(w.result.settings.look, {"lower": True, "bg": 0, "fg": 5,
                                                  "border": 5})
        self.assertEqual(len(cruncher.decode(w.result.data, "petscii_mono")[0][0]), 1000)
        self.assertIn("LOWER CASE SET", w.c64_pane.title.text())
        # all 256 characters of the lower / upper case set
        w.petset_combo.setCurrentIndex(0)
        w.apply_image()
        self.assertTrue(w.result.settings.look["lower"])
        self.assertEqual(w.result.settings.petscii_rom, "lower")
        self.shot(w, "17_petscii_text_mono")
        with tempfile.TemporaryDirectory() as d:
            files = w.export_to(Path(d), "mono")
            self.assertTrue(files.prg.exists())
        w.steady_combo.setCurrentIndex(2)                       # a change must last 3 frames
        self.assertEqual(w.result.settings.steady, 3)
        self.assertLessEqual(w.result.size, size)
        # the preset "C64 start screen": 2 colours with shading, light blue on blue
        w.preset_combo.activated.emit(1)
        w.apply_image()
        s = w.result.settings
        self.assertEqual((s.petscii_scheme, s.petscii_set, s.fg, s.bg, s.border),
                         ("shade", "all", 14, 6, -1))
        self.assertEqual(s.look["border"], 14)
        self.assertEqual(w.preset_combo.currentIndex(), 0)
        self.assertTrue(w.border_combo.isVisibleTo(w))
        self.assertIn("SHADING", w.c64_pane.title.text())
        w.frame_slider.setValue(w.result.frames // 2)
        self.shot(w, "18_petscii_shade")
        w.border_combo.setCurrentIndex(1)                       # black border
        w.apply_image()
        self.assertEqual(w.result.settings.look["border"], 0)
        w.steady_combo.setCurrentIndex(0)
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_turbo_packer(self):
        from anim8or.core import turbo
        w = self.make_window()
        w.open_file(str(DATA / "clip_16x9.mp4"))
        w.set_packer("turbo")
        w.set_colours("colour")
        w.fps_spin.setValue(25)
        r = w.result
        self.assertEqual((r.settings.packer, r.settings.crunch_mode), ("turbo", "colour"))
        self.assertIn("keeps up", w.fps_warning.text())
        self.assertTrue(w.colours_combo.model().item(3).isEnabled())   # PETSCII too
        self.assertEqual(len(turbo.decode(r.data, "colour")[0][0]), 1000)
        with tempfile.TemporaryDirectory() as d:
            files = w.export_to(Path(d), "turbo")
            self.assertTrue(files.prg.exists())
            w.set_target("easyflash")
            files = w.export_to(Path(d), "turbo_ef")
            self.assertEqual(files.crt.read_bytes()[:16], b"C64 CARTRIDGE   ")
        self.shot(w, "15_turbo")
        w.close()

    @unittest.skipUnless(have_module("av"), "PyAV not installed")
    def test_sound_panel(self):
        from anim8or.core import audio
        from anim8or.ui import soundplay
        w = self.make_window()
        w.open_file(str(DATA / "clip_sound.mp4"))
        self.assertFalse(w.sound_box.isEnabled())                 # a .prg has no sound
        w.set_target("easyflash")
        w.set_sound("8k")
        if not w.clip.has_audio:
            self.skipTest("test clip without sound")
        self.assertTrue(w.sound_box.isEnabled())
        before = w.result.sound
        w.s_compress.setValue(0)
        w.s_volume.setValue(-12)                                 # quieter: other samples
        self.assertEqual(w.result.settings.fx.volume_db, -12)
        self.assertNotEqual(w.result.sound, before)
        self.assertEqual(len(w.result.sound), len(before))       # same length
        played = []
        old = soundplay.play
        soundplay.play = lambda wav: played.append(wav) or True
        try:
            w.play_sound("6581")
            w.play_sound("source")
        finally:
            soundplay.play = old
        self.assertEqual([p[:4] for p in played], [b"RIFF", b"RIFF"])
        self.shot(w, "16_sound")
        w.reset_fx()
        self.assertEqual(w.result.settings.fx, audio.SoundFx())
        w.close()

    def test_memory_warning_and_fit(self):
        from anim8or.core import packer
        w = self.make_window()
        with tempfile.TemporaryDirectory() as d:
            # 300 different noise pictures (about 260 bytes each) do not fit into the C64
            rng = np.random.default_rng(4)
            frames = [(rng.random((25, 40)) > 0.5).astype(np.uint8) for _ in range(300)]
            p = make_gif(Path(d) / "noise.gif", frames, [200] * len(frames))
            w.open_file(str(p))
            w.fps_spin.setValue(5)
            self.assertGreater(w.result.size, packer.DATA_LIMIT)
            self.assertFalse(w.export_btn.isEnabled())
            over = w.result.size - packer.DATA_LIMIT
            self.assertIn("too large", w.mem_state.text())
            self.assertIn(f"{over:,} bytes", w.mem_state.text())       # how much
            self.assertIn(f"limit {packer.DATA_LIMIT:,}", w.mem_bar.format())
            self.assertIn("fits: about", w.mem_state.text())
            w.apply_theme("night")
            self.shot(w, "05_too_large_night")
            w.fit_to_memory("shorten")
            self.assertLessEqual(w.result.size, packer.DATA_LIMIT)
            self.assertTrue(w.export_btn.isEnabled())
            self.assertEqual(w.result.settings.fps, 5)
            w.apply_theme("day")
            self.shot(w, "06_after_fit_day")
        w.close()

    def test_help_and_info(self):
        from anim8or.ui.dialogs import HelpDialog, InfoDialog
        for theme_name in ("day", "night"):
            h = HelpDialog(theme_name)
            h.show()
            text = h.browser.toPlainText()
            for needle in ("Quick start", "How the packer works", "ACME player script",
                           "in-house development", "Fit to memory", "Quarter blocks",
                           "data format version 4"):
                self.assertIn(needle, text)
            self.shot(h, f"07_help_{theme_name}")
            h.close()
            i = InfoDialog(theme_name)
            i.show()
            text = i.browser.toPlainText()
            self.assertIn("Idea and packer by IT-Dummkopfen", text)
            self.assertIn("in-house development", text)
            self.assertIn("0.9a", i.windowTitle() + text)
            self.shot(i, f"08_info_{theme_name}")
            i.close()


if __name__ == "__main__":
    unittest.main()
