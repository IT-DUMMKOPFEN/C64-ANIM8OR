"""Makes the 6 screenshots for the README / release (temporary helper)."""
import os, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
import tempfile
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, tempfile.mkdtemp())
app = QApplication([]); app.setStyle("Fusion")
from anim8or.ui.main_window import MainWindow
from anim8or.ui.dialogs import InfoDialog
OUT = Path("shots"); OUT.mkdir(exist_ok=True)
CLIP = "sunset.mp4"

def win():
    w = MainWindow(synchronous=True)
    w.set_target("prg"); w.set_packer("nibble"); w.set_colours("bw"); w.set_quality("full")
    w.ask_cb.setChecked(False); w.steady_combo.setCurrentIndex(0); w.reset_fx()
    w.petset_combo.setCurrentIndex(0); w.petrom_combo.setCurrentIndex(0)
    w.petscheme_combo.setCurrentIndex(0)
    w.resize(1360, 860); w.show(); app.processEvents()
    w.open_file(CLIP); app.processEvents()
    return w

def frame(w, pos=0.45):
    w.frame_slider.setValue(int((w.result.frames - 1) * pos)); app.processEvents()

def shot(widget, name):
    for _ in range(3): app.processEvents()
    widget.grab().save(str(OUT / f"{name}.png")); print("saved", name)

w = win()
w.apply_theme("day"); frame(w); shot(w, "1_black_and_white_day")
w.set_quality("quarter"); w.fps_spin.setValue(8); frame(w); shot(w, "2_quarter_blocks_day")
w.set_quality("full"); w.set_packer("acx"); w.set_colours("colour"); w.fps_spin.setValue(8)
w.apply_theme("night"); frame(w); shot(w, "3_16_colours_night")
w.set_colours("petscii"); frame(w); shot(w, "4_petscii_characters_night")
w.preset_combo.setCurrentIndex(1); w._petscii_preset(1)
if hasattr(w, "apply_image") and w.apply_btn.isVisibleTo(w): w.apply_image()
frame(w); shot(w, "5_petscii_c64_start_screen_night")
w.close()
i = InfoDialog("night"); i.show(); shot(i, "6_info_version_1_0")
