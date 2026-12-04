"""The main window of C64-ANIM8OR."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
                               QMenu, QMessageBox, QProgressBar, QProgressDialog,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QStyle,
                               QToolButton, QVBoxLayout, QWidget)

from .. import APP_NAME, AUTHOR, STATUS, VERSION
from ..core import export as exporter
from ..core import audio, packer, project, video
from ..core.imageproc import Adjustments, preview_adjusted, symbols_to_rgb
from . import soundplay, theme
from .dialogs import HelpDialog, InfoDialog
from .tasks import Task, TaskRunner
from .widgets import LabeledSlider, Pane, bits_to_qimage, pil_to_qimage, rgb_to_qimage

VIDEO_SUFFIXES = (".gif", ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi")
OPEN_FILTER = ("Animations and videos (*.gif *.mp4 *.m4v *.mov *.webm *.mkv *.avi);;"
               "GIF animations (*.gif);;MP4 videos (*.mp4 *.m4v);;All files (*)")
GEOMETRY_TEXT = {
    "native": "C64-sized picture, used 1:1 (centred)",
    "scaled": "C64 proportions, scaled down",
    "crop": "centre 4:3 area used",
}
RESOURCES = Path(__file__).resolve().parent.parent / "resources"
QUALITY_TEXT = {
    "full": "Full blocks  ·  40 × 25",
    "quarter": "Quarter blocks  ·  80 × 50",
}
QUALITY_HINT = {
    "full": "One black or white block per character cell. Smallest data, longest animations.",
    "quarter": "Every character cell shows 2 × 2 quarter blocks (16 PETSCII characters): "
               "sharper, but needs about 2.5 to 4.5 times the memory and more time to decode "
               "on the C64.",
}
PANE_TITLE = {"full": "C64 RESULT  ·  40 × 25", "quarter": "C64 RESULT  ·  80 × 50 QUARTER BLOCKS",
              "grey": "C64 RESULT  ·  40 × 25  ·  5 GREYS", "colour": "C64 RESULT  ·  40 × 25  ·  16 COLOURS",
              "petscii": "C64 RESULT  ·  PETSCII  ·  256 CHARACTERS  ·  16 COLOURS"}
PACKER_TEXT = {
    "nibble": "ANIM8OR nibble packer",
    "acx": "ACX cruncher  (much smaller)",
    "turbo": "TURBO  (fastest, for high frame rates)",
    "delta": "DELTA  (fast, about 30 % smaller than TURBO)",
    "huff": "DELTA + Huffman  (nearly as small as ACX, faster)",
}
PACKER_HINT = {
    "nibble": "The original run-length packer (formats v3 / v4). Black and white only.",
    "acx": "LZ cruncher that copies from the previous frame (also shifted, for motion): "
           "usually 35-65 % of the nibble packer's size. Needed for PETSCII. "
           "The C64 needs time to decrunch: good up to about 12 fps.",
    "turbo": "Byte format: only the cells that change are copied - the C64 keeps up "
             "even at 25 fps, with sound too. The data is about 2-3 times the ACX size: "
             "made for the EasyFlash cartridge.",
    "delta": "Like TURBO, but against the frame just before (the C64 first copies the "
             "cells that changed last time) and with runs of one colour: about 30 % "
             "smaller, still fast - good up to about 20-25 fps.",
    "huff": "DELTA with a Huffman code: about half of TURBO, nearly as small as ACX, "
            "but the C64 decodes it much faster than ACX - good up to about 15-20 fps.",
}
TARGET_TEXT = {
    "prg": "Program  (.prg, about 48 KB)",
    "easyflash": "EasyFlash cartridge  (.crt, about 1 MB)",
    "d64": "Disk  (.d64, 160 KB, streams from the 1541)",
}
SOUND_TEXT = {"off": "No sound", "4k": "Sound  4 kHz", "6k": "Sound  6 kHz", "8k": "Sound  8 kHz"}
COLOURS_TEXT = {
    "bw": "Black / white",
    "grey": "Grey  ·  black, 3 greys, white",
    "colour": "16 colours",
    "petscii": "PETSCII characters",
}

PETSCII_SET_TEXT = {
    "all": "Characters: all 256",
    "full": "Characters: full PETSCII, text preferred",
    "text": "Characters: text + reversed (no graphics)",
    "chars": "Characters: letters, digits, signs only",
}
PETSCII_ROM_TEXT = {"upper": "Character set: upper case + graphics",
                    "lower": "Character set: lower + upper case"}
PETSCII_SCHEME_TEXT = {"colour": "16 colours", "grey": "Grey levels", "mono": "One colour",
                       "shade": "2 colours with shading"}
# PETSCII colour presets: (name, scheme, character set, text, background, border)
PETSCII_PRESETS = (("C64 start screen: light blue on blue", "shade", "all", 14, 6, -1),
                   ("Green on black", "shade", "all", 5, 0, -1),
                   ("Black on white", "shade", "all", 0, 1, -1))
C64_COLOUR_NAMES = ("black", "white", "red", "cyan", "purple", "green", "blue", "yellow",
                    "orange", "brown", "light red", "dark grey", "grey", "light green",
                    "light blue", "light grey")


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:04.1f}"


def fmt_left(t: float) -> str:
    """Time still to wait: '12 s', '2 min 05 s'."""
    t = int(round(t))
    return f"{t} s" if t < 60 else f"{t // 60} min {t % 60:02d} s"


class MainWindow(QMainWindow):
    def __init__(self, synchronous: bool = False):
        super().__init__()
        self.synchronous = synchronous            # used by the tests: no worker threads
        self.settings_store = QSettings(AUTHOR, APP_NAME)
        self.runner = TaskRunner(self)
        self.clip: video.SourceClip | None = None
        self.result: project.Result | None = None
        self.frame_pos = 0
        self._gen = 0
        self._busy_fit = False
        self._updating = False
        self._import_cancel = False
        self._preview_cache: dict = {}
        self.theme_name = self._initial_theme()

        self.setWindowTitle(f"{APP_NAME} {VERSION} - {STATUS}")
        icon = RESOURCES / "icon.png"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setAcceptDrops(True)
        self.resize(1280, 800)

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._next_frame)
        self.recompute_timer = QTimer(self)
        self.recompute_timer.setSingleShot(True)
        self.recompute_timer.setInterval(150)
        self.recompute_timer.timeout.connect(self.recompute)
        # image changes while the film is not playing: only the frame on screen is
        # calculated (a preview); "Apply to the whole film" calculates the film
        self._pending: project.Settings | None = None     # the changed settings
        self._pending_frames: dict = {}                   # source frame -> (symbols, thr)
        self._play_after = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(60)
        self.preview_timer.timeout.connect(self.show_frame)

        self._build_actions()
        self._build_menu_and_toolbar()
        self._build_central()
        self._build_statusbar()
        self.apply_theme(self.theme_name)
        saved_quality = self.settings_store.value("quality")
        if saved_quality in project.QUALITIES:
            self.set_quality(saved_quality)
        saved = self.settings_store.value("packer")
        if saved in project.PACKERS:
            self.set_packer(saved)
        saved = self.settings_store.value("target")
        if saved in project.TARGETS:
            self.set_target(saved)
        saved = self.settings_store.value("sound")
        if saved in project.SOUNDS:
            self.set_sound(saved)
        try:
            v = str(self.settings_store.value("sound_fx", "")).split("|")
            if len(v) == 7:
                self.set_sound_fx(audio.SoundFx(
                    volume_db=float(v[0]), normalize=bool(int(v[1])), compress=int(v[2]),
                    denoise=int(v[3]), highpass=int(v[4]), treble_db=float(v[5]),
                    gate=bool(int(v[6]))))
        except (ValueError, TypeError):
            pass
        saved = self.settings_store.value("colours")
        if saved in project.COLOUR_MODES:
            self.set_colours(saved)
        from ..core import petscii as petmod
        for k, w, allowed in (("petscii_set", self.petset_combo, petmod.CHARSETS),
                              ("petscii_scheme", self.petscheme_combo, petmod.SCHEMES)):
            v = self.settings_store.value(k)
            if v in allowed:
                w.setCurrentIndex(allowed.index(v))
        # the ROM set; before it could be chosen the text choices used lower case
        rom = self.settings_store.value("petscii_rom")
        if rom not in petmod.ROMS:
            rom = "lower" if petmod.lower_set(self.petset_combo.currentData() or "all") \
                else "upper"
        self.petrom_combo.setCurrentIndex(petmod.ROMS.index(rom))
        for k, w in (("fg", self.fg_combo), ("bg", self.bg_combo)):
            try:
                v = int(self.settings_store.value(k, -1))
            except (TypeError, ValueError):
                v = -1
            if 0 <= v <= 15:
                w.setCurrentIndex(v)
        try:
            v = int(self.settings_store.value("border", -1))
        except (TypeError, ValueError):
            v = -1
        if -1 <= v <= 15:
            self.border_combo.setCurrentIndex(v + 1)
        try:
            saved_steady = int(self.settings_store.value("steady", 1))
        except (TypeError, ValueError):
            saved_steady = 1
        if saved_steady in project.STEADY:
            self.steady_combo.setCurrentIndex(project.STEADY.index(saved_steady))
        if self.target() == "d64" and (self.colours() != "bw"
                                       or self.packer() not in project.DISK_PACKERS):
            self._updating_combo(lambda: self.set_target("prg"))
        self.ask_cb.setChecked(str(self.settings_store.value("ask_again", "false")).lower()
                               in ("true", "1"))
        self._update_mode_widgets()
        self._fps_warning()
        self._set_clip_loaded(False)
        geo = self.settings_store.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    # ------------------------------------------------------------------ setup

    def _initial_theme(self) -> str:
        saved = self.settings_store.value("theme")
        if saved in theme.THEMES:
            return saved
        try:
            if QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark:
                return "night"
        except AttributeError:
            pass
        return "day"

    def _build_actions(self) -> None:
        self.act_open = QAction("Open…", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.setToolTip("Open a GIF animation or a video (MP4 …)")
        self.act_open.triggered.connect(self.open_dialog)

        self.act_export = QAction("Export…", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export.setToolTip("Save the data (.asm), the player (.asm) and the program (.prg)")
        self.act_export.triggered.connect(self.export_dialog)

        self.act_night = QAction("Night mode", self)
        self.act_night.setCheckable(True)
        self.act_night.setShortcut(QKeySequence("Ctrl+T"))
        self.act_night.setToolTip("Switch between day mode and the C64-blue night mode")
        self.act_night.toggled.connect(lambda on: self.apply_theme("night" if on else "day"))

        self.act_play = QAction("Play", self)
        self.act_play.setShortcut(QKeySequence("Space"))
        self.act_play.triggered.connect(self.toggle_play)

        self.act_help = QAction("Help", self)
        self.act_help.setShortcut(QKeySequence.StandardKey.HelpContents)
        self.act_help.triggered.connect(self.show_help)

        self.act_info = QAction("Info", self)
        self.act_info.triggered.connect(self.show_info)

        self.act_quit = QAction("Quit", self)
        self.act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        self.act_quit.triggered.connect(self.close)

    def _build_menu_and_toolbar(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction(self.act_open)
        m.addAction(self.act_export)
        m.addSeparator()
        m.addAction(self.act_quit)
        m = mb.addMenu("&View")
        m.addAction(self.act_night)
        m.addAction(self.act_play)
        m = mb.addMenu("&Help")
        m.addAction(self.act_help)
        m.addAction(self.act_info)

        tb = self.addToolBar("Main")
        tb.setObjectName("mainToolbar")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        for a in (self.act_open, self.act_export):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.act_night)
        tb.addSeparator()
        tb.addAction(self.act_help)
        tb.addAction(self.act_info)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        badge = QLabel(f"{APP_NAME}  {VERSION}  ·  {STATUS.upper()}  ")
        badge.setObjectName("badge")
        badge.setToolTip("Stable version 1.0. Please report problems in the GitHub issues.")
        tb.addWidget(badge)

    def _build_central(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 4, 10, 6)
        root.setSpacing(10)

        # ---- left: previews and transport --------------------------------
        left = QVBoxLayout()
        panes = QHBoxLayout()
        panes.setSpacing(10)
        self.src_pane = Pane("SOURCE", "Open a GIF animation or a video\n(File ▸ Open… or drag a file here)")
        self.c64_pane = Pane(PANE_TITLE[project.DEFAULT_QUALITY], "The C64 version appears here")
        panes.addWidget(self.src_pane, 1)
        panes.addWidget(self.c64_pane, 1)
        left.addLayout(panes, 1)

        transport = QHBoxLayout()
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.setToolTip("Play / pause the preview (Space)")
        self.play_btn.clicked.connect(self.toggle_play)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._slider_moved)
        self.time_label = QLabel("00:00.0 / 00:00.0")
        self.time_label.setObjectName("muted")
        self.fps_label = QLabel("")
        self.fps_label.setObjectName("paneTitle")
        transport.addWidget(self.play_btn)
        transport.addWidget(self.frame_slider, 1)
        transport.addWidget(self.time_label)
        transport.addSpacing(10)
        transport.addWidget(self.fps_label)
        left.addLayout(transport)
        root.addLayout(left, 1)

        # ---- right: settings ------------------------------------------------
        panel = QWidget()
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 0, 4, 0)
        pl.setSpacing(4)

        g = QGroupBox("Output")
        v = QVBoxLayout(g)
        self.target_combo = QComboBox()
        for k in project.TARGETS:
            self.target_combo.addItem(TARGET_TEXT[k], k)
        self.target_combo.setToolTip("A program for a disk / SD card, or an EasyFlash "
                                     "cartridge image that plays at power-on (needs the "
                                     "ACX cruncher)")
        self.target_combo.currentIndexChanged.connect(self._target_changed)
        self.sound_combo = QComboBox()
        for k in project.SOUNDS:
            self.sound_combo.addItem(SOUND_TEXT[k], k)
        self.sound_combo.setToolTip("EasyFlash only: the sound of the video as 4-bit samples "
                                    "(through the SID volume). Higher rates sound better but "
                                    "use more memory and C64 time.")
        self.sound_combo.currentIndexChanged.connect(self._sound_changed)
        self.sound_hint = QLabel("")
        self.sound_hint.setObjectName("muted")
        self.sound_hint.setWordWrap(True)
        self.sound_hint.setMinimumHeight(self.sound_hint.fontMetrics().height() * 2 + 4)
        v.addWidget(self.target_combo)
        v.addWidget(self.sound_combo)
        v.addWidget(self.sound_hint)
        pl.addWidget(g)

        # ---- the sound: preparation and preview ----
        g = QGroupBox("Sound")
        self.sound_box = g
        v = QVBoxLayout(g)
        self.s_volume = LabeledSlider("Volume", -12, 12, 0, "{:+d} dB",
                                      tooltip="After normalising: louder (some peaks are "
                                              "clipped) or quieter")
        self.s_compress = LabeledSlider("Compression", 0, 100, 50, "{:d} %",
                                        tooltip="Lifts quiet passages above the 4-bit steps - "
                                                "the most important setting against noise")
        self.s_denoise = LabeledSlider("Noise reduction", 0, 100, 0, "{:d} %",
                                       tooltip="Removes steady background noise (hiss, hum) "
                                               "of the source; too much sounds hollow")
        self.s_treble = LabeledSlider("Treble", 0, 9, 3, "+{:d} dB",
                                      tooltip="More treble above about 1.5 kHz: clearer speech")
        self.hp_combo = QComboBox()
        for hz in audio.HIGHPASS:
            self.hp_combo.addItem("Low cut: off" if not hz else f"Low cut: below {hz} Hz", hz)
        self.hp_combo.setCurrentIndex(audio.HIGHPASS.index(audio.SoundFx().highpass))
        self.hp_combo.setToolTip("Removes rumble and hum below this frequency")
        self.norm_cb = QCheckBox("Normalise (as loud as possible)")
        self.norm_cb.setChecked(True)
        self.gate_cb = QCheckBox("Silent pauses (no hiss)")
        self.gate_cb.setChecked(True)
        for w in (self.s_volume, self.s_compress, self.s_denoise, self.s_treble):
            w.valueChanged.connect(self._fx_changed)
            v.addWidget(w)
        self.hp_combo.currentIndexChanged.connect(self._fx_changed)
        self.norm_cb.toggled.connect(self._fx_changed)
        self.gate_cb.toggled.connect(self._fx_changed)
        v.addWidget(self.hp_combo)
        v.addWidget(self.norm_cb)
        v.addWidget(self.gate_cb)
        row = QHBoxLayout()
        self.play6581_btn = QPushButton("▶ 6581")
        self.play6581_btn.setToolTip("Listen: the C64 sound on the old SID (6581)")
        self.play8580_btn = QPushButton("▶ 8580")
        self.play8580_btn.setToolTip("Listen: the C64 sound on the new SID (8580, with the "
                                     "digi fix)")
        self.playsrc_btn = QPushButton("▶ Source")
        self.playsrc_btn.setToolTip("Listen: the original sound of the range")
        self.stop_btn = QPushButton("■")
        self.stop_btn.setToolTip("Stop")
        self.play6581_btn.clicked.connect(lambda: self.play_sound("6581"))
        self.play8580_btn.clicked.connect(lambda: self.play_sound("8580"))
        self.playsrc_btn.clicked.connect(lambda: self.play_sound("source"))
        self.stop_btn.clicked.connect(soundplay.stop)
        for b in (self.play6581_btn, self.play8580_btn, self.playsrc_btn, self.stop_btn):
            row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout()
        self.savewav_btn = QPushButton("Save WAV …")
        self.savewav_btn.setToolTip("Save the C64 sound (8580) as a WAV file")
        self.savewav_btn.clicked.connect(self.save_sound_wav)
        self.fxreset_btn = QPushButton("Defaults")
        self.fxreset_btn.clicked.connect(self.reset_fx)
        row.addWidget(self.savewav_btn)
        row.addWidget(self.fxreset_btn)
        v.addLayout(row)
        self.fx_hint = QLabel("The C64 finds out which SID it has: the old 6581 plays the "
                              "samples as they are, the new 8580 gets the digi fix.")
        self.fx_hint.setObjectName("muted")
        self.fx_hint.setWordWrap(True)
        v.addWidget(self.fx_hint)
        pl.addWidget(g)

        g = QGroupBox("Packer and colours")
        v = QVBoxLayout(g)
        self.packer_combo = QComboBox()
        for k in project.PACKERS:
            self.packer_combo.addItem(PACKER_TEXT[k], k)
        self.packer_combo.setToolTip("How the frames are stored in the C64 memory")
        self.packer_combo.currentIndexChanged.connect(self._packer_changed)
        self.packer_hint = QLabel(PACKER_HINT[project.DEFAULT_PACKER])
        self.packer_hint.setObjectName("muted")
        self.packer_hint.setWordWrap(True)
        self.colours_combo = QComboBox()
        for k in project.COLOUR_MODES:
            self.colours_combo.addItem(COLOURS_TEXT[k], k)
        self.colours_combo.setToolTip("Grey and 16 colours need the ACX cruncher. Every "
                                      "character cell (8 × 8 pixels) gets one colour.")
        self.colours_combo.currentIndexChanged.connect(self._colours_changed)
        self.stability_spin = QSpinBox()
        self.stability_spin.setRange(0, 40)
        self.stability_spin.setValue(8)
        self.stability_spin.setSuffix(" %")
        self.stability_spin.setPrefix("PETSCII stability ")
        self.stability_spin.setToolTip(
            "PETSCII only: a character cell keeps last frame's character and colour if "
            "the new choice is at most this much better. Higher = calmer picture, "
            "smaller data and a faster C64; 0 = always the best character.")
        self.stability_spin.valueChanged.connect(lambda *_: self._changed())
        from ..core import petscii as petmod
        self.petset_combo = QComboBox()
        for k in petmod.CHARSETS:
            self.petset_combo.addItem(PETSCII_SET_TEXT[k], k)
        self.petset_combo.setToolTip(
            "Which characters: all 256; all with text characters preferred; letters, "
            "digits and signs with their reversed forms; or without them")
        self.petrom_combo = QComboBox()
        for k in petmod.ROMS:
            self.petrom_combo.addItem(PETSCII_ROM_TEXT[k], k)
        self.petrom_combo.setToolTip(
            "Which of the two character sets of the C64 ROM: upper case and graphics "
            "(after power-on), or lower and upper case (fewer graphics characters; "
            "Shift + Commodore). The C64 shows one set at a time.")
        self.petscheme_combo = QComboBox()
        for k in petmod.SCHEMES:
            self.petscheme_combo.addItem(PETSCII_SCHEME_TEXT[k], k)
        self.petscheme_combo.setToolTip("A colour per character (16 colours or grey levels), "
                                        "or all characters in one colour")
        self.fg_combo = QComboBox()
        self.bg_combo = QComboBox()
        for c, name in enumerate(C64_COLOUR_NAMES):
            self.fg_combo.addItem(f"Text: {name}", c)
            self.bg_combo.addItem(f"Background: {name}", c)
        self.fg_combo.setCurrentIndex(petmod.DEFAULT_FG)
        self.bg_combo.setCurrentIndex(petmod.DEFAULT_BG)
        self.border_combo = QComboBox()
        self.border_combo.addItem("Border: like the characters", -1)
        for c, name in enumerate(C64_COLOUR_NAMES):
            self.border_combo.addItem(f"Border: {name}", c)
        self.border_combo.setToolTip("The colour of the screen border. 'Like the characters': "
                                     "the text colour (one colour, 2 colours) or the "
                                     "background (16 colours, grey)")
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("Colour presets …", None)
        for k, p in enumerate(PETSCII_PRESETS):
            self.preset_combo.addItem(p[0], k)
        self.preset_combo.setToolTip("Sets the colour scheme, the character set and the "
                                     "colours at once")
        self.preset_combo.activated.connect(self._petscii_preset)
        for w in (self.petset_combo, self.petrom_combo, self.petscheme_combo, self.fg_combo,
                  self.bg_combo, self.border_combo):
            w.currentIndexChanged.connect(self._petscii_look_changed)
        self.steady_combo = QComboBox()
        self.steady_combo.addItem("Flicker filter: off", 1)
        for n in project.STEADY[1:]:
            self.steady_combo.addItem(f"Flicker filter: a change must last {n} frames", n)
        self.steady_combo.setToolTip(
            "Drops short flickers (threshold noise, dithering): a cell only takes a new "
            "value that stays for at least this many frames. Works with every packer "
            "and colour mode; often 15-40 % smaller data and a calmer picture. "
            "Fast, thin movements can lose detail.")
        self.steady_combo.currentIndexChanged.connect(self._steady_changed)
        self.ask_cb = QCheckBox("At the end ask PLAY AGAIN? (Y/N)")
        self.ask_cb.setToolTip("ACX cruncher or EasyFlash. Off: the animation loops forever. "
                               "On: after the last frame the C64 asks; N resets the C64.")
        self.ask_cb.toggled.connect(lambda on: self.settings_store.setValue("ask_again", on))
        v.addWidget(self.packer_combo)
        v.addWidget(self.packer_hint)
        v.addWidget(self.colours_combo)
        v.addWidget(self.petrom_combo)
        v.addWidget(self.petset_combo)
        v.addWidget(self.petscheme_combo)
        v.addWidget(self.preset_combo)
        v.addWidget(self.fg_combo)
        v.addWidget(self.bg_combo)
        v.addWidget(self.border_combo)
        v.addWidget(self.stability_spin)
        v.addWidget(self.steady_combo)
        v.addWidget(self.ask_cb)
        pl.addWidget(g)

        g = QGroupBox("Quality")
        v = QVBoxLayout(g)
        self.quality_combo = QComboBox()
        for q in project.QUALITIES:
            self.quality_combo.addItem(QUALITY_TEXT[q], q)
        self.quality_combo.setToolTip("Full blocks: 40 × 25 cells (data format v3). "
                                      "Quarter blocks: 80 × 50 points (data format v4).")
        self.quality_combo.currentIndexChanged.connect(self._quality_changed)
        self.quality_hint = QLabel(QUALITY_HINT[project.DEFAULT_QUALITY])
        self.quality_hint.setObjectName("muted")
        self.quality_hint.setWordWrap(True)
        v.addWidget(self.quality_combo)
        v.addWidget(self.quality_hint)
        pl.addWidget(g)

        g = QGroupBox("Frame rate and range")
        f = QFormLayout(g)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(project.FPS_MIN, project.FPS_MAX)
        self.fps_spin.setValue(project.DEFAULT_FPS)
        self.fps_spin.setSuffix(" fps")
        self.fps_spin.setToolTip(f"Frames per second on the C64 ({project.FPS_MIN}-{project.FPS_MAX})")
        self.fps_spin.valueChanged.connect(self._fps_changed)
        f.addRow("Frames per second", self.fps_spin)
        self.fps_warning = QLabel("")
        self.fps_warning.setObjectName("warning")
        self.fps_warning.setWordWrap(True)
        self.fps_warning.setVisible(False)
        f.addRow(self.fps_warning)
        self.start_spin = QDoubleSpinBox()
        self.end_spin = QDoubleSpinBox()
        for sp in (self.start_spin, self.end_spin):
            sp.setDecimals(2)
            sp.setSingleStep(0.1)
            sp.setSuffix(" s")
            sp.valueChanged.connect(self._changed)
        self.start_spin.setToolTip("Start of the part of the source that is converted")
        self.end_spin.setToolTip("End of the part of the source that is converted")
        f.addRow("Start", self.start_spin)
        f.addRow("End", self.end_spin)
        self.whole_btn = QPushButton("Use the whole clip")
        self.whole_btn.clicked.connect(self._use_whole_clip)
        f.addRow(self.whole_btn)
        pl.addWidget(g)

        g = QGroupBox("Image")
        v = QVBoxLayout(g)
        self.s_brightness = LabeledSlider("Brightness", -100, 100, 0, "{:+d}")
        self.s_contrast = LabeledSlider("Contrast", -100, 100, 0, "{:+d}")
        self.s_gamma = LabeledSlider("Gamma", 20, 300, 100, "{:.2f}", 0.01,
                                     "Above 1 brightens the mid tones, below 1 darkens them")
        self.s_saturation = LabeledSlider("Saturation", 0, 200, 100, "{:d} %")
        self.s_red = LabeledSlider("Red", 0, 200, 100, "{:d} %", tooltip="Strength of the red channel")
        self.s_green = LabeledSlider("Green", 0, 200, 100, "{:d} %", tooltip="Strength of the green channel")
        self.s_blue = LabeledSlider("Blue", 0, 200, 100, "{:d} %", tooltip="Strength of the blue channel")
        self.image_sliders = [self.s_brightness, self.s_contrast, self.s_gamma, self.s_saturation,
                              self.s_red, self.s_green, self.s_blue]
        for s in self.image_sliders:
            s.valueChanged.connect(self._image_changed)
            v.addWidget(s)
        self.invert_cb = QCheckBox("Invert (swap black and white)")
        self.invert_cb.toggled.connect(self._image_changed)
        v.addWidget(self.invert_cb)
        pl.addWidget(g)

        g = QGroupBox("Black / white")
        v = QVBoxLayout(g)
        self.auto_cb = QCheckBox("Automatic threshold")
        self.auto_cb.setChecked(True)
        self.auto_cb.setToolTip("Finds the threshold that separates dark and bright areas best "
                                "(Otsu's method, over all frames of the range)")
        self.auto_cb.toggled.connect(self._auto_toggled)
        self.s_threshold = LabeledSlider("Threshold", 1, 255, 128, "{:d}",
                                         tooltip="Brightness from which a cell becomes white")
        self.s_threshold.valueChanged.connect(self._image_changed)
        self.s_threshold.setEnabled(False)
        v.addWidget(self.auto_cb)
        v.addWidget(self.s_threshold)
        self.reset_btn = QPushButton("Reset image settings")
        self.reset_btn.clicked.connect(self._reset_image)
        v.addWidget(self.reset_btn)
        self.apply_img_btn = QPushButton("Apply to the whole film")
        self.apply_img_btn.setObjectName("primary")
        self.apply_img_btn.setToolTip("The image settings are only shown for the frame on "
                                      "screen - this calculates the whole film with them")
        self.apply_img_btn.clicked.connect(self.apply_image)
        self.apply_img_btn.setVisible(False)
        v.addWidget(self.apply_img_btn)
        pl.addWidget(g)

        pl.addStretch(1)

        # long entries (packer descriptions) must not make the panel wider than
        # the scroll area: the combo boxes take the width they get and show the
        # full text in their list
        for combo in panel.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            combo.view().setMinimumWidth(380)
        for lab in panel.findChildren(QLabel):
            if lab.wordWrap():
                lab.setMinimumWidth(0)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        bar = scroll.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        scroll.setFixedWidth(346 + bar)                  # the panel + the scroll bar
        self.settings_scroll = scroll
        root.addWidget(scroll)
        self.setCentralWidget(central)

    def _build_statusbar(self) -> None:
        self.fit_btn = QToolButton()
        self.fit_btn.setObjectName("fitButton")
        self.fit_btn.setText("Fit to memory  ▾")
        self.fit_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.fit_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.fit_btn.setToolTip("Make the animation fit into the C64 memory")
        fit_menu = QMenu(self.fit_btn)
        self.act_fit_shorten = QAction("Shorten the animation (keep the frame rate)", self)
        self.act_fit_shorten.triggered.connect(lambda: self.fit_to_memory("shorten"))
        self.act_fit_fps = QAction("Lower the frame rate (keep the length)", self)
        self.act_fit_fps.triggered.connect(lambda: self.fit_to_memory("fps"))
        fit_menu.addAction(self.act_fit_shorten)
        fit_menu.addAction(self.act_fit_fps)
        self.fit_btn.setMenu(fit_menu)
        self.export_btn = QPushButton("Export ASM + PRG…")
        self.export_btn.setObjectName("primary")
        self.export_btn.clicked.connect(self.export_dialog)

        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(8, 2, 8, 2)
        lay.setSpacing(10)
        title = QLabel("C64 MEMORY")
        title.setObjectName("paneTitle")
        self.mem_bar = QProgressBar()
        self.mem_bar.setRange(0, packer.DATA_LIMIT)
        self.mem_bar.setValue(0)
        self.mem_bar.setMinimumWidth(320)
        self.mem_bar.setFormat(f"0 / {packer.DATA_LIMIT:,} bytes")
        self.mem_bar.setProperty("state", "ok")
        self.mem_state = QLabel("No animation")
        self.mem_state.setObjectName("memState")
        self.mem_state.setToolTip("Use 'Fit to memory' when the animation is too large")
        self.mem_state.setProperty("state", "ok")
        self.mem_info = QLabel("")
        self.mem_info.setObjectName("muted")
        # while the app calculates: how far it is and how long it still takes
        self.calc_bar = QProgressBar()
        self.calc_bar.setObjectName("calcBar")
        self.calc_bar.setRange(0, 1000)
        self.calc_bar.setMinimumWidth(300)
        self.calc_bar.setVisible(False)
        self._calc_t0 = 0.0
        lay.addWidget(title)
        lay.addWidget(self.mem_bar, 1)
        lay.addWidget(self.calc_bar)
        lay.addWidget(self.mem_state)
        lay.addWidget(self.mem_info)
        lay.addSpacing(6)
        self.apply_btn = QPushButton("Apply to the whole film")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.setToolTip("The image settings are only shown for the frame on screen "
                                  "- this calculates the whole film with them")
        self.apply_btn.clicked.connect(self.apply_image)
        self.apply_btn.setVisible(False)
        lay.addWidget(self.apply_btn)
        lay.addWidget(self.fit_btn)
        lay.addWidget(self.export_btn)
        sb.addPermanentWidget(w, 1)

    # ------------------------------------------------------------------ theme

    def apply_theme(self, name: str) -> None:
        self.theme_name = name
        app = QApplication.instance()
        app.setPalette(theme.palette(name))
        app.setStyleSheet(theme.stylesheet(name))
        t = theme.THEMES[name]
        for pane in (self.src_pane, self.c64_pane):
            pane.view.set_colours(t["screen_border"], "#9a9a9a")
        self.act_night.blockSignals(True)
        self.act_night.setChecked(name == "night")
        self.act_night.blockSignals(False)
        self.settings_store.setValue("theme", name)

    def _restyle(self, widget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    # ------------------------------------------------------------------ import

    def open_dialog(self) -> None:
        start = self.settings_store.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open animation or video", start, OPEN_FILTER)
        if path:
            self.open_file(path)

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        urls = e.mimeData().urls() if e.mimeData().hasUrls() else []
        if urls and urls[0].toLocalFile().lower().endswith(VIDEO_SUFFIXES):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        urls = e.mimeData().urls()
        if urls:
            self.open_file(urls[0].toLocalFile())

    def open_file(self, path: str) -> None:
        self.settings_store.setValue("last_dir", str(Path(path).parent))
        self.stop_play()
        if self.synchronous:
            try:
                clip = video.load(path)
            except video.ImportError_ as e:
                self._error("Import failed", str(e))
                return
            self.set_clip(clip)
            return
        self._import_cancel = False
        dlg = QProgressDialog(f"Reading {os.path.basename(path)} …", "Cancel", 0, 1000, self)
        dlg.setWindowTitle("Import")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(300)
        dlg.setValue(0)

        def cancelled() -> bool:
            return self._import_cancel

        dlg.canceled.connect(lambda: setattr(self, "_import_cancel", True))
        task = Task(video.load, path, cancel=cancelled, with_progress=True)

        def done(clip):
            dlg.reset()
            self.set_clip(clip)

        def failed(msg):
            dlg.reset()
            if msg:
                self._error("Import failed", msg)

        self.runner.start(task, done, failed, lambda p: dlg.setValue(int(p * 1000)))

    def set_clip(self, clip: video.SourceClip) -> None:
        self.clip = clip
        self.result = None
        self.frame_pos = 0
        self._preview_cache = {}
        self._updating = True
        for sp in (self.start_spin, self.end_spin):
            sp.setRange(0.0, round(clip.duration, 2))
        self.start_spin.setValue(0.0)
        self.end_spin.setValue(round(clip.duration, 2))
        self._updating = False
        src = f"{clip.name}  ·  {clip.width} × {clip.height}  ·  {GEOMETRY_TEXT[clip.geometry]}"
        if clip.kind == "Video":
            src += f"  ·  {clip.source_fps:.2f} fps"
        if clip.truncated:
            src += f"  ·  only the first {video.MAX_SECONDS // 60} minutes imported"
        self.src_pane.info.setText(src)
        self.src_pane.title.setText(f"SOURCE  ·  {clip.kind.upper()}  ·  {fmt_time(clip.duration)}")
        self._set_clip_loaded(True)
        self.recompute()
        if clip.truncated:
            self._info("Long video", f"Only the first {video.MAX_SECONDS // 60} minutes were imported.")

    def _set_clip_loaded(self, loaded: bool) -> None:
        for w in (self.play_btn, self.frame_slider, self.quality_combo, self.fps_spin,
                  self.packer_combo, self.colours_combo, self.target_combo, self.steady_combo,
                  self.start_spin, self.end_spin,
                  self.whole_btn, self.reset_btn, self.fit_btn, self.invert_cb, self.auto_cb,
                  *self.image_sliders):
            w.setEnabled(loaded)
        self.act_play.setEnabled(loaded)
        self._update_mode_widgets()
        self._update_export_state()

    # ------------------------------------------------------------------ settings

    def current_settings(self) -> project.Settings:
        adj = Adjustments(
            brightness=self.s_brightness.value(), contrast=self.s_contrast.value(),
            gamma=round(self.s_gamma.value() / 100.0, 2), saturation=self.s_saturation.value(),
            red=self.s_red.value(), green=self.s_green.value(), blue=self.s_blue.value(),
            invert=self.invert_cb.isChecked(), threshold=self.s_threshold.value(),
            auto_threshold=self.auto_cb.isChecked())
        return project.Settings(fps=self.fps_spin.value(), start=self.start_spin.value(),
                                end=self.end_spin.value(), adj=adj, quality=self.quality(),
                                packer=self.packer(), colours=self.colours(),
                                target=self.target(), sound=self.sound(),
                                stability=float(self.stability_spin.value()),
                                steady=int(self.steady_combo.currentData() or 1),
                                fx=self.sound_fx(),
                                petscii_set=self.petset_combo.currentData() or "all",
                                petscii_rom=self.petrom_combo.currentData() or "upper",
                                petscii_scheme=self.petscheme_combo.currentData() or "colour",
                                fg=int(self.fg_combo.currentData() or 0),
                                bg=int(self.bg_combo.currentData() or 0),
                                border=int(self.border_combo.currentData()
                                           if self.border_combo.currentData() is not None
                                           else -1))

    def _petscii_preset(self, index: int) -> None:
        k = self.preset_combo.itemData(index)
        self.preset_combo.setCurrentIndex(0)
        if k is None:
            return
        _, scheme, charset, fg, bg, border = PETSCII_PRESETS[k]
        from ..core import petscii as petmod
        self._updating = True
        self.petscheme_combo.setCurrentIndex(petmod.SCHEMES.index(scheme))
        self.petset_combo.setCurrentIndex(petmod.CHARSETS.index(charset))
        self.petrom_combo.setCurrentIndex(petmod.ROMS.index("upper"))
        self.fg_combo.setCurrentIndex(fg)
        self.bg_combo.setCurrentIndex(bg)
        self.border_combo.setCurrentIndex(border + 1)
        self._updating = False
        self._petscii_look_changed()

    def _petscii_look_changed(self, *_args) -> None:
        if self._updating:
            return
        for k, w in (("petscii_set", self.petset_combo), ("petscii_scheme", self.petscheme_combo),
                     ("petscii_rom", self.petrom_combo),
                     ("fg", self.fg_combo), ("bg", self.bg_combo),
                     ("border", self.border_combo)):
            self.settings_store.setValue(k, w.currentData())
        self._update_mode_widgets()
        self._image_changed()

    def sound_fx(self) -> audio.SoundFx:
        return audio.SoundFx(volume_db=float(self.s_volume.value()),
                             normalize=self.norm_cb.isChecked(),
                             compress=self.s_compress.value(),
                             denoise=self.s_denoise.value(),
                             highpass=int(self.hp_combo.currentData() or 0),
                             treble_db=float(self.s_treble.value()),
                             gate=self.gate_cb.isChecked())

    def set_sound_fx(self, fx: audio.SoundFx) -> None:
        self._updating = True
        self.s_volume.setValue(int(round(fx.volume_db)))
        self.s_compress.setValue(fx.compress)
        self.s_denoise.setValue(fx.denoise)
        self.s_treble.setValue(int(round(fx.treble_db)))
        self.hp_combo.setCurrentIndex(audio.HIGHPASS.index(fx.highpass))
        self.norm_cb.setChecked(fx.normalize)
        self.gate_cb.setChecked(fx.gate)
        self._updating = False
        self._fx_changed()

    def reset_fx(self) -> None:
        self.set_sound_fx(audio.SoundFx())

    def _fx_changed(self, *_args) -> None:
        """Only the sound changes: no new conversion of the picture."""
        if self._updating:
            return
        fx = self.sound_fx()
        self.settings_store.setValue("sound_fx", "|".join(
            str(x) for x in (fx.volume_db, int(fx.normalize), fx.compress, fx.denoise,
                             fx.highpass, fx.treble_db, int(fx.gate))))
        r = self.result
        if r is None or self.clip is None:
            return
        import dataclasses
        s = dataclasses.replace(r.settings, fx=fx)
        snd = r.sound
        if r.sound is not None:
            try:
                snd = project.sound_for(self.clip, s, len(r.bits))
            except audio.AudioError:
                snd = None
        self.result = dataclasses.replace(r, settings=s, sound=snd)

    def _sound_ready(self) -> bool:
        r = self.result
        return r is not None and self.clip is not None and r.settings.sound != "off" \
            and r.sound is not None

    def play_sound(self, which: str) -> None:
        if not self._sound_ready():
            self.statusBar().showMessage("No sound: choose the EasyFlash cartridge and a "
                                         "sound rate (the file must have sound).", 6000)
            return
        r = self.result
        try:
            wav = project.sound_preview(self.clip, r.settings, len(r.bits),
                                        sid=which if which != "source" else "8580",
                                        original=which == "source")
        except audio.AudioError as e:
            self.statusBar().showMessage(str(e), 6000)
            return
        if not soundplay.play(wav):
            self.statusBar().showMessage("No audio player found (Linux: install pulseaudio-"
                                         "utils, pipewire or alsa-utils). Use 'Save WAV'.",
                                         8000)

    def save_sound_wav(self) -> None:
        if not self._sound_ready():
            return
        name, _ = QFileDialog.getSaveFileName(self, "Save the C64 sound", "c64_sound.wav",
                                              "WAV (*.wav)")
        if not name:
            return
        r = self.result
        Path(name).write_bytes(project.sound_preview(self.clip, r.settings, len(r.bits)))

    def quality(self) -> str:
        return self.quality_combo.currentData() or project.DEFAULT_QUALITY

    def set_quality(self, quality: str) -> None:
        self.quality_combo.setCurrentIndex(project.QUALITIES.index(quality))

    def packer(self) -> str:
        return self.packer_combo.currentData() or project.DEFAULT_PACKER

    def set_packer(self, packer_name: str) -> None:
        self.packer_combo.setCurrentIndex(project.PACKERS.index(packer_name))

    def colours(self) -> str:
        return self.colours_combo.currentData() or project.DEFAULT_COLOURS

    def set_colours(self, colours: str) -> None:
        self.colours_combo.setCurrentIndex(project.COLOUR_MODES.index(colours))

    def target(self) -> str:
        return self.target_combo.currentData() or project.DEFAULT_TARGET

    def set_target(self, target: str) -> None:
        self.target_combo.setCurrentIndex(project.TARGETS.index(target))

    def sound(self) -> str:
        """The sound setting that applies (off unless EasyFlash)."""
        s = self.sound_combo.currentData() or project.DEFAULT_SOUND
        return s if self.target() == "easyflash" else "off"

    def set_sound(self, sound: str) -> None:
        self.sound_combo.setCurrentIndex(project.SOUNDS.index(sound))

    def end_mode(self) -> int:
        """1 = ask PLAY AGAIN? (Y/N) at the end (ACX players only)."""
        ok = self.packer() != "nibble" or self.target() == "easyflash"
        return 1 if self.ask_cb.isChecked() and ok else 0

    def _mode_key(self) -> str:
        """full, quarter, grey or colour - used for titles and frame-rate warnings."""
        return self.colours() if self.colours() != "bw" else self.quality()

    def _update_mode_widgets(self) -> None:
        """Enable only the combinations that exist: grey and colour need the cruncher
        and full blocks; the question at the end needs the cruncher."""
        acx = self.packer() != "nibble"
        ef = self.target() == "easyflash"
        has_audio = bool(self.clip is not None and getattr(self.clip, "has_audio", False))
        self.sound_combo.setEnabled(ef and has_audio)
        self.sound_combo.setVisible(self.target() != "d64")
        self.sound_box.setVisible(ef and has_audio)
        self.sound_box.setEnabled(ef and has_audio and self.sound() != "off")
        if self.target() == "d64":
            self.sound_hint.setText("The disk version has no sound (the drive is busy "
                                    "with the picture).")
        elif not ef:
            self.sound_hint.setText("Sound is possible on the EasyFlash cartridge.")
        elif self.clip is not None and not has_audio:
            self.sound_hint.setText("This file has no sound.")
        elif self.sound() != "off":
            kb = audio.CPU_HZ / audio.RATES[self.sound()] / 2 / 1024
            self.sound_hint.setText(f"4-bit samples: {kb:.1f} KB per second.")
        else:
            self.sound_hint.setText("")
        disk = self.target() == "d64"
        model = self.colours_combo.model()
        for i, k in enumerate(project.COLOUR_MODES):
            item = model.item(i)
            if item is not None:
                item.setEnabled(k == "bw" or acx and not disk)
        pmodel = self.packer_combo.model()
        for i, k in enumerate(project.PACKERS):
            item = pmodel.item(i)
            if item is not None:
                item.setEnabled(not disk or k in project.DISK_PACKERS)
        qmodel = self.quality_combo.model()
        qitem = qmodel.item(project.QUALITIES.index("quarter"))
        if qitem is not None:
            qitem.setEnabled(self.colours() == "bw")
        loaded = self.clip is not None
        self.ask_cb.setEnabled(acx or ef)
        pet = self.colours() == "petscii"
        self.stability_spin.setVisible(pet)
        self.petset_combo.setVisible(pet)
        self.petrom_combo.setVisible(pet)
        self.petscheme_combo.setVisible(pet)
        self.fg_combo.setVisible(pet and self.petscheme_combo.currentData() in ("mono", "shade"))
        self.bg_combo.setVisible(pet)
        self.border_combo.setVisible(pet)
        self.preset_combo.setVisible(pet)
        self.packer_hint.setText(PACKER_HINT[self.packer()])
        bw = self.colours() == "bw"
        self.auto_cb.setText("Automatic threshold" if bw else
                             "Automatic levels" if self.colours() == "grey" else
                             "Automatic (not used for colour)")
        self.auto_cb.setEnabled(loaded and self.colours() == "bw" or
                                loaded and self.colours() == "grey")
        self.s_threshold.setEnabled(loaded and bw and not self.auto_cb.isChecked())
        title = PANE_TITLE[self._mode_key()]
        if self._mode_key() == "petscii":
            title = "C64 RESULT  ·  PETSCII  ·  " + {
                "all": "ALL CHARACTERS", "full": "FULL, TEXT PREFERRED",
                "text": "TEXT + REVERSED", "chars": "LETTERS, DIGITS, SIGNS"}[
                self.petset_combo.currentData() or "all"] + "  ·  " + {
                "upper": "UPPER CASE SET", "lower": "LOWER CASE SET"}[
                self.petrom_combo.currentData() or "upper"] + "  ·  " + {
                "colour": "16 COLOURS", "grey": "GREY", "mono": "ONE COLOUR",
                "shade": "2 COLOURS, SHADING"}[
                self.petscheme_combo.currentData() or "colour"]
        self.c64_pane.title.setText(title)
        self.export_btn.setText("Export ASM + CRT…" if ef else
                                "Export ASM + D64…" if disk else "Export ASM + PRG…")

    def apply_settings(self, s: project.Settings) -> None:
        self._updating = True
        self.set_target(s.target)
        if s.target == "easyflash":
            self.set_sound(s.sound)
        self.set_packer(s.packer)
        self.set_colours(s.colours)
        self.set_quality(s.quality)
        self.fps_spin.setValue(s.fps)
        self.start_spin.setValue(s.start)
        self.end_spin.setValue(s.end)
        a = s.adj
        self.s_brightness.setValue(a.brightness)
        self.s_contrast.setValue(a.contrast)
        self.s_gamma.setValue(round(a.gamma * 100))
        self.s_saturation.setValue(a.saturation)
        self.s_red.setValue(a.red)
        self.s_green.setValue(a.green)
        self.s_blue.setValue(a.blue)
        self.invert_cb.setChecked(a.invert)
        self.auto_cb.setChecked(a.auto_threshold)
        self.s_threshold.setValue(a.threshold)
        self._updating = False
        self._fps_warning()
        self.recompute()

    def _changed(self, *_args) -> None:
        if self._updating or self.clip is None:
            return
        if self.synchronous:
            self.recompute()
        else:
            self.recompute_timer.start()

    def _image_changed(self, *_args) -> None:
        """An image setting (brightness ... threshold, PETSCII look) changed. While the
        film does not play only the frame on screen is calculated."""
        if self._updating or self.clip is None:
            return
        if self.result is None or self.play_timer.isActive():
            self._changed()
            return
        try:
            s = self.current_settings()
        except ValueError:
            self._changed()
            return
        self._pending = s
        self._pending_frames = {}
        self._set_pending_ui(True)
        if self.synchronous:
            self.show_frame()
        else:
            self.preview_timer.start()

    def _set_pending_ui(self, on: bool) -> None:
        self.apply_btn.setVisible(on)
        self.apply_img_btn.setVisible(on)
        if on:
            self.export_btn.setEnabled(False)
            self.export_btn.setToolTip("Apply the image settings to the whole film first")
            self.mem_state.setText("Image changed: only this frame is shown")
            self.mem_state.setProperty("state", "warn")      # (the bar keeps its colour)
            self._restyle(self.mem_state)
            self.mem_state.setToolTip("The bar still shows the film with the old settings. "
                                      "'Apply to the whole film' calculates it again.")

    def apply_image(self) -> None:
        """Calculate the whole film with the changed image settings."""
        if self._pending is None:
            return
        self._pending = None
        self._pending_frames = {}
        self.recompute_timer.stop()
        self.recompute()

    def _fps_changed(self, *_args) -> None:
        self._fps_warning()
        self._changed()

    def _quality_changed(self, *_args) -> None:
        q = self.quality()
        self.settings_store.setValue("quality", q)
        self.quality_hint.setText(QUALITY_HINT[q])
        self._update_mode_widgets()
        self._fps_warning()
        self._changed()

    def _packer_changed(self, *_args) -> None:
        self.settings_store.setValue("packer", self.packer())
        if self.packer() == "nibble" and self.colours() != "bw":
            self._updating_combo(lambda: self.set_colours("bw"))
        self._update_mode_widgets()
        self._fps_warning()
        self._changed()

    def _target_changed(self, *_args) -> None:
        t = self.target()
        self.settings_store.setValue("target", t)
        if t == "easyflash":
            self.ask_cb.setChecked(True)            # a cartridge asks at the end
        if t == "d64":                              # black/white, ACX / TURBO / DELTA
            if self.colours() != "bw":
                self._updating_combo(lambda: self.set_colours("bw"))
            if self.packer() not in project.DISK_PACKERS:
                self._updating_combo(lambda: self.set_packer("acx"))
        self._update_mode_widgets()
        self._fps_warning()
        self._changed()

    def _sound_changed(self, *_args) -> None:
        self.settings_store.setValue("sound", self.sound_combo.currentData())
        self._update_mode_widgets()
        self._fps_warning()
        self._changed()

    def _colours_changed(self, *_args) -> None:
        c = self.colours()
        if c != "bw" and self.packer() == "nibble":           # e.g. set by code
            self._updating_combo(lambda: self.set_packer("acx"))
        if c != "bw" and self.quality() != "full":
            self._updating_combo(lambda: self.set_quality("full"))
            self.quality_hint.setText(QUALITY_HINT["full"])
        self.settings_store.setValue("colours", c)
        self._update_mode_widgets()
        self._fps_warning()
        self._changed()

    def _steady_changed(self, *_args) -> None:
        self.settings_store.setValue("steady", int(self.steady_combo.currentData() or 1))
        self._changed()

    def _updating_combo(self, fn) -> None:
        old = self._updating
        self._updating = True
        try:
            fn()
        finally:
            self._updating = old

    def _speed_warning(self) -> bool:
        """ACX: show the result of the speed simulation. Returns True if shown."""
        r = self.result
        if r is None or r.settings.packer == "nibble" or not hasattr(r.stats, "frame_info"):
            return False
        from ..core import disk, speed
        mode = r.settings.crunch_mode
        if r.settings.packer in ("turbo", "delta", "huff"):
            mode = r.settings.packer + "_" + mode
        if r.settings.target == "d64":
            try:
                rep = disk.speed_check(r.stats.frame_info, r.settings.crunch_mode,
                                       r.settings.format, r.settings.fps)
            except disk.DiskError as e:
                self.fps_warning.setText(f"⚠ {e}")
                self.fps_warning.setObjectName("warning")
                self._restyle(self.fps_warning)
                self.fps_warning.setVisible(True)
                return True
        else:
            rep = speed.check(r.stats.frame_info, mode, r.settings.fps,
                              r.settings.period if r.sound else None)
        text, ok = rep.text(), rep.ok
        if r.fps_asked:
            text = (f"ⓘ Frame rate lowered from {r.fps_asked} to {r.settings.fps} fps for the "
                    f"whole film: at {r.fps_asked} fps the C64 would fall behind the sound. "
                    "Picture and sound now stay together.")
            ok = False
        elif r.sound and not ok and project.in_sync(r):
            text += "  (Picture and sound stay together: it catches up.)"
        self.fps_warning.setText(text)
        self.fps_warning.setObjectName("muted" if ok else "warning")
        self._restyle(self.fps_warning)
        self.fps_warning.setVisible(True)
        return True

    def _fps_warning(self) -> None:
        if self.packer() != "nibble" and self._speed_warning():
            return
        q = self._mode_key()
        limit = project.fps_warn(self.packer(), q, self.sound())
        what = {"quarter": "with quarter blocks ", "grey": "in grey ",
                "colour": "in colour "}.get(q, "")
        if self.sound() != "off":
            what += "with sound "
        self.fps_warning.setText(
            f"⚠ {limit} fps or more {what}may be too many frames per second: frames with "
            "lots of detail can take longer than one frame time to decode on the C64, "
            "and the animation then plays slower.")
        self.fps_warning.setVisible(self.fps_spin.value() >= limit)

    def _auto_toggled(self, on: bool) -> None:
        self.s_threshold.setEnabled(not on and self.clip is not None and self.colours() == "bw")
        if not on and self.result is not None:
            self._updating = True
            self.s_threshold.setValue(self.result.threshold)     # start from the auto value
            self._updating = False
        self._image_changed()

    def _use_whole_clip(self) -> None:
        if self.clip is None:
            return
        self._updating = True
        self.start_spin.setValue(0.0)
        self.end_spin.setValue(round(self.clip.duration, 2))
        self._updating = False
        self._changed()

    def _reset_image(self) -> None:
        self._updating = True
        for s in self.image_sliders:
            s.reset()
        self.invert_cb.setChecked(False)
        self.auto_cb.setChecked(True)
        self.s_threshold.reset()
        self.s_threshold.setEnabled(False)
        self._updating = False
        self._image_changed()

    # ------------------------------------------------------------------ conversion

    def recompute(self) -> None:
        if self.clip is None:
            return
        self._pending = None                        # the film gets all changes
        self._pending_frames = {}
        self._set_pending_ui(False)
        s = self.current_settings()
        if s.end <= s.start:
            self.result = None
            self._show_result_state("The range is empty (End must be after Start).")
            return
        self._gen += 1
        gen = self._gen
        if self.synchronous:
            self._result_ready(gen, project.convert_in_sync(self.clip, s))
            return
        self.mem_state.setText("Calculating …")
        self._calc_t0 = time.monotonic()
        self._calc_progress(gen, 0.0)
        self.calc_bar.setVisible(True)
        task = Task(project.convert_in_sync, self.clip, s, with_progress=True)
        self.runner.start(task, lambda r, g=gen: self._result_ready(g, r),
                          lambda msg, g=gen: self._calc_failed(g, msg),
                          lambda f, g=gen: self._calc_progress(g, f))

    def _calc_progress(self, gen: int, f: float) -> None:
        if gen != self._gen:
            return                                   # an older calculation
        self.calc_bar.setValue(int(f * 1000))
        text = f"Calculating  {f:.0%}"
        took = time.monotonic() - self._calc_t0
        if f >= 0.03 and took >= 1.0:
            left = took * (1.0 - f) / f
            text += "  ·  " + ("almost done" if left < 1.5 else f"about {fmt_left(left)} left")
        self.calc_bar.setFormat(text)
        self.mem_state.setText("Calculating …")

    def _calc_failed(self, gen: int, msg: str) -> None:
        if gen == self._gen:
            self.calc_bar.setVisible(False)
            self._show_result_state("The conversion failed.") if self.result is None \
                else self._show_result_state()
        self._error("Conversion failed", msg)

    def _result_ready(self, gen: int, result: project.Result) -> None:
        if gen != self._gen:
            return                                   # an older calculation - ignore
        self.calc_bar.setVisible(False)
        self.result = result
        if self._play_after:
            self._play_after = False
            QTimer.singleShot(0, self.toggle_play)
        n = result.frames
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(0, n - 1))
        self.frame_pos = min(self.frame_pos, max(0, n - 1))
        self.frame_slider.setValue(self.frame_pos)
        self.frame_slider.blockSignals(False)
        if result.settings.adj.auto_threshold and result.settings.colours == "bw":
            self.s_threshold.set_value_text(f"auto: {result.threshold}")
        self._show_result_state()
        self._fps_warning()
        self.show_frame()
        if self.play_timer.isActive():
            self.play_timer.setInterval(round(1000 / result.settings.fps))

    def _show_result_state(self, problem: str = "") -> None:
        r = self.result
        if r is None:
            self.mem_bar.setValue(0)
            self.mem_bar.setFormat(f"0 / {packer.DATA_LIMIT:,} bytes")
            self._set_mem_state("warn", problem or "No animation")
            self.mem_info.setText("")
            self._update_export_state()
            return
        size = r.size
        limit = r.limit
        pct = 100.0 * size / limit
        self.mem_bar.setRange(0, limit)
        self.mem_bar.setValue(min(size, limit))
        self.mem_bar.setFormat(f"{size:,} / {limit:,} bytes  ({pct:.1f} %)")
        self.mem_state.setToolTip("Use 'Fit to memory' when the animation is too large")
        if size > limit:
            over = size - limit
            where = {"easyflash": "the cartridge", "d64": "the disk"}.get(r.settings.target,
                                                                         "the C64 memory")
            self.mem_bar.setFormat(f"{size:,} bytes  ·  limit {limit:,}  ·  "
                                   f"{over:,} bytes too many")
            hint = ""
            if r.duration:
                secs = r.duration * limit / size * 0.97
                fps = int(r.settings.fps * limit / size)
                hint = f"  ·  fits: about {fmt_time(secs)}" + (f" or {fps} fps" if fps >= 1
                                                               else "")
            self._set_mem_state("bad", f"✖ {over / limit:.0%} too large ({over:,} bytes)"
                                + hint)
            self.mem_state.setToolTip(
                f"The animation needs {size:,} bytes, {where} holds {limit:,} bytes: "
                f"{over:,} bytes ({100.0 * over / limit:.1f} %) too many.\n"
                "Use 'Fit to memory' to shorten it or to lower the frame rate.")
        elif pct > 90:
            self._set_mem_state("warn", "⚠ Almost full")
        else:
            self._set_mem_state("ok", "✔ Fits on the disk" if r.settings.target == "d64"
                                else "✔ Fits into the C64")
        q = {"bw": "black/white", "quarter": "quarter blocks", "grey": "grey",
             "colour": "16 colours", "petscii": "PETSCII",
             "petscii_mono": "PETSCII"}[r.settings.crunch_mode]
        pk = {"acx": "ACX", "turbo": "TURBO", "delta": "DELTA",
              "huff": "HUFF"}.get(r.settings.packer, "nibble")
        if r.settings.target == "easyflash":
            pk += "  ·  EasyFlash"
            if r.sound_bytes:
                pk += f"  ·  sound {r.sound_bytes:,} B"
            elif r.sound_note:
                pk += "  ·  no sound"
        elif r.settings.target == "d64":
            pk += "  ·  disk"
        rate = f"{r.size / r.duration:,.0f} B/s  ·  " if r.duration else ""
        self.mem_info.setText(f"{r.frames:,} frames  ·  {fmt_time(r.duration)}  ·  "
                              f"{r.settings.fps} fps"
                              + (f" (lowered from {r.fps_asked})" if r.fps_asked else "")
                              + f"  ·  {q}  ·  {rate}{pk}")
        self._update_export_state()

    def _set_mem_state(self, state: str, text: str) -> None:
        self.mem_state.setText(text)
        for w in (self.mem_state, self.mem_bar):
            w.setProperty("state", state)
            self._restyle(w)

    def _update_export_state(self) -> None:
        r = self.result
        ok = r is not None and r.frames > 0 and r.fits
        self.export_btn.setEnabled(ok)
        self.act_export.setEnabled(ok)
        if r is not None and not r.fits:
            tip = "The animation does not fit into the C64 memory. Use 'Fit to memory' first."
        elif r is None:
            tip = "Open an animation first."
        else:
            tip = "Save the data (.asm), the player (.asm) and the program (.prg)"
        self.export_btn.setToolTip(tip)

    # ------------------------------------------------------------------ fit to memory

    def fit_to_memory(self, mode: str) -> None:
        if self.clip is None or self._busy_fit:
            return
        s = self.current_settings()
        if self.result is not None and self.result.fits:
            self._info("Fit to memory", "The animation already fits into the C64 memory.")
            return
        fn = project.fit_by_shortening if mode == "shorten" else project.fit_by_lower_fps

        def done(new):
            self._busy_fit = False
            QApplication.restoreOverrideCursor()
            if new is None:
                if mode == "shorten":
                    msg = "Not even a single frame fits. Try other image settings."
                else:
                    msg = ("Even at 3 fps the animation is too large. "
                           "Use 'Shorten the animation' or choose a shorter range.")
                self._info("Fit to memory", msg)
                return
            self.apply_settings(new)
            if mode == "shorten":
                self.statusBar().showMessage(f"Shortened: End = {new.end:.2f} s", 6000)
            else:
                self.statusBar().showMessage(f"Frame rate lowered to {new.fps} fps", 6000)

        if self.synchronous:
            self._busy_fit = True
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            done(fn(self.clip, s))
            return
        self._busy_fit = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

        def failed(msg):
            self._busy_fit = False
            QApplication.restoreOverrideCursor()
            self._error("Fit to memory failed", msg)

        self.runner.start(Task(fn, self.clip, s), done, failed)

    # ------------------------------------------------------------------ preview

    def toggle_play(self) -> None:
        if self.play_timer.isActive():
            self.stop_play()
        elif self._pending is not None:                # play the film as it now is
            self._play_after = True
            self.apply_image()
        elif self.result is not None and self.result.frames > 1:
            self.play_timer.start(round(1000 / self.result.settings.fps))
            self.play_btn.setText("❚❚  Pause")

    def stop_play(self) -> None:
        self.play_timer.stop()
        self.play_btn.setText("▶  Play")

    def _next_frame(self) -> None:
        if self.result is None or self.result.frames == 0:
            self.stop_play()
            return
        self.frame_pos = (self.frame_pos + 1) % self.result.frames
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(self.frame_pos)
        self.frame_slider.blockSignals(False)
        self.show_frame()

    def _slider_moved(self, v: int) -> None:
        self.frame_pos = v
        self.show_frame()

    def _source_image(self, index: int):
        img = self._preview_cache.get(index)
        if img is None:
            if len(self._preview_cache) > 200:
                self._preview_cache.clear()
            img = self.clip.preview_image(index)
            self._preview_cache[index] = img
        return img

    def show_frame(self) -> None:
        r = self.result
        if r is None or r.frames == 0 or self.clip is None:
            self.src_pane.view.set_image(None)
            self.c64_pane.view.set_image(None)
            return
        i = min(self.frame_pos, r.frames - 1)
        src_index = int(r.indices[i])
        s = self._pending or r.settings
        sym, threshold = r.bits[i], r.threshold
        if self._pending is not None:                 # the changed image: this frame only
            if src_index not in self._pending_frames:
                if len(self._pending_frames) > 50:
                    self._pending_frames.clear()
                try:
                    self._pending_frames[src_index] = project.frame_preview(self.clip, s,
                                                                            src_index)
                except Exception:  # noqa: BLE001 - keep the film as it is
                    self._pending_frames[src_index] = (r.bits[i], r.threshold)
                    s = r.settings
            sym, threshold = self._pending_frames[src_index]
        img = preview_adjusted(self._source_image(src_index), s.adj)
        self.src_pane.view.set_image(pil_to_qimage(img), smooth=self.clip.geometry != "native")
        cm = s.colours
        if cm == "bw":
            self.c64_pane.view.set_image(bits_to_qimage(sym), smooth=False)
            extra = (f"threshold {threshold}"
                     f"{' (auto)' if s.adj.auto_threshold else ''}")
        else:
            rgb = symbols_to_rgb(sym, cm, s.look)
            if cm == "petscii":                      # with the border colour around it
                from ..core.imageproc import C64_PALETTE
                rgb = np.pad(np.asarray(rgb, np.uint8), ((16, 16), (16, 16), (0, 0)))
                rgb[:16] = rgb[-16:] = C64_PALETTE[s.border_colour]
                rgb[:, :16] = rgb[:, -16:] = C64_PALETTE[s.border_colour]
            self.c64_pane.view.set_image(rgb_to_qimage(rgb), smooth=False)
            extra = {"grey": "5 grey levels", "colour": "16 C64 colours",
                     "petscii": "PETSCII characters"}[cm]
        if self._pending is not None:
            extra += "  ·  preview of this frame - press 'Apply to the whole film'"
        fps = r.settings.fps
        t = i / fps
        self.c64_pane.info.setText(f"Frame {i + 1:,} / {r.frames:,}  ·  {extra}")
        self.time_label.setText(f"{fmt_time(t)} / {fmt_time(r.duration)}")
        self.fps_label.setText(f"PREVIEW  {fps} FPS")

    # ------------------------------------------------------------------ export

    def export_dialog(self) -> None:
        r = self.result
        if r is None or r.frames == 0:
            self._info("Export", "Open an animation first.")
            return
        if not r.fits:
            self._warn("Too large for the C64",
                       f"The animation needs {r.size:,} bytes, but only {r.limit:,} bytes "
                       "of C64 memory are available.\n\nUse 'Fit to memory', a shorter range or a "
                       "lower frame rate.")
            return
        start_dir = self.settings_store.value("export_dir", str(Path.home()))
        cart = r.settings.target == "easyflash"
        dsk = r.settings.target == "d64"
        ext = ".crt" if cart else ".d64" if dsk else ".prg"
        default = Path(start_dir) / (exporter.safe_base_name(self.clip.name) + ext)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export: choose folder and name", str(default),
            "EasyFlash cartridge (*.crt)" if cart else "1541 disk (*.d64)" if dsk
            else "C64 program (*.prg)")
        if not path:
            return
        self.export_to(Path(path).parent, Path(path).stem)

    def export_to(self, folder: Path, base: str):
        r = self.result
        try:
            acx = r.settings.packer != "nibble"
            fmt = r.settings.format
            title = self.clip.name if self.clip else base
            if r.settings.target == "easyflash":
                sound = r.sound
                period = r.settings.period if r.sound else None
                files = exporter.export_easyflash(
                    r.data, r.bits, r.settings.fps, folder, base, title=title,
                    crunch_mode=r.settings.crunch_mode, quarter=r.quarter, period=period,
                    sound=sound, end_mode=self.end_mode(), nibble=fmt, look=r.settings.look)
            elif r.settings.target == "d64":
                files = exporter.export_d64(
                    r.data, r.bits, r.settings.fps, folder, base, title=title,
                    crunch_mode=r.settings.crunch_mode, fmt=fmt, end_mode=self.end_mode(),
                    frame_info=r.stats.frame_info)
            else:
                files = exporter.export(r.data, r.bits, r.settings.fps, folder, base,
                                        title=title, quarter=r.quarter,
                                        crunch_mode=r.settings.crunch_mode if acx else None,
                                        end_mode=self.end_mode(),
                                        turbo_fmt=fmt if fmt >= 2 else 0,
                                        look=r.settings.look)
        except (exporter.ExportError, OSError) as e:
            self._error("Export failed", str(e))
            return None
        self.settings_store.setValue("export_dir", str(folder))
        if not self.synchronous:
            box = QMessageBox(self)
            box.setWindowTitle("Export finished")
            box.setIcon(QMessageBox.Icon.Information)
            if isinstance(files, exporter.CartFiles):
                how = ("The .crt starts the film at power-on: in VICE drag it into the window "
                       "(or x64sc -cartcrt), on a real C64 write it to an EasyFlash with EasyProg "
                       "or use an Ultimate / Kung Fu Flash.")
            elif isinstance(files, exporter.DiskFiles):
                how = ("Start the disk with LOAD\"*\",8,1 and RUN. The film streams from the "
                       "disk with a fast loader: it needs a real 1541 (or a fully compatible "
                       "drive, e.g. the Ultimate's 1541 emulation, or VICE with true drive "
                       "emulation) - SD2IEC and similar devices do not run it.")
            else:
                how = ("The .prg runs directly in VICE or on a C64 (LOAD\"" + files.prg.stem.upper()
                       + "\",8,1 and RUN).")
            box.setText("Saved:\n\n" + "\n".join(f"• {p.name}" for p in files.all())
                        + f"\n\nin {folder}\n\n" + how)
            open_btn = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Ok)
            box.exec()
            if box.clickedButton() is open_btn:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        return files

    # ------------------------------------------------------------------ dialogs

    def show_help(self) -> None:
        HelpDialog(self.theme_name, self).exec()

    def show_info(self) -> None:
        InfoDialog(self.theme_name, self).exec()

    def _error(self, title: str, msg: str) -> None:
        if self.synchronous:
            raise RuntimeError(f"{title}: {msg}")
        QMessageBox.critical(self, title, msg)

    def _warn(self, title: str, msg: str) -> None:
        if not self.synchronous:
            QMessageBox.warning(self, title, msg)

    def _info(self, title: str, msg: str) -> None:
        if not self.synchronous:
            QMessageBox.information(self, title, msg)

    def closeEvent(self, e) -> None:  # noqa: N802
        self._import_cancel = True
        self.stop_play()
        self.settings_store.setValue("geometry", self.saveGeometry())
        self.runner.wait(3000)
        super().closeEvent(e)
