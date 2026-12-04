"""Help page and Info page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QTextBrowser, QVBoxLayout)

from .. import APP_NAME, AUTHOR, STATUS, VERSION
from ..core import packer
from . import theme

RESOURCES = Path(__file__).resolve().parent.parent / "resources"


def _css(name: str) -> str:
    t = theme.THEMES[name]
    head = t["accent"] if name == "day" else "#ffffff"
    return f"""
body {{ color: {t['text']}; background-color: {t['panel']}; font-size: 13px; }}
h1 {{ color: {head}; font-size: 22px; margin-top: 4px; }}
h2 {{ color: {head}; font-size: 17px; margin-top: 22px; }}
h3 {{ color: {head}; font-size: 14px; margin-top: 14px; }}
a {{ color: {t['link']}; }}
code, pre, tt {{ font-family: Menlo, Consolas, 'DejaVu Sans Mono', monospace; }}
pre {{ background-color: {t['bg']}; padding: 8px; }}
td, th {{ padding: 3px 8px; }}
th {{ text-align: left; color: {head}; }}
.note {{ color: {t['warn']}; }}
.muted {{ color: {t['muted']}; }}
.badge {{ color: {t['badge']}; font-weight: bold; }}
"""


def _fill(html: str, name: str) -> str:
    values = {"{{CSS}}": _css(name), "{{VERSION}}": VERSION, "{{APP}}": APP_NAME,
              "{{STATUS}}": STATUS, "{{AUTHOR}}": AUTHOR,
              "{{LIMIT}}": f"{packer.DATA_LIMIT:,}"}
    for k, v in values.items():
        html = html.replace(k, v)
    return html


class HelpDialog(QDialog):
    def __init__(self, theme_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} {VERSION} - Help")
        self.resize(900, 760)
        lay = QVBoxLayout(self)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        html = (RESOURCES / "help.html").read_text(encoding="utf-8")
        self.browser.setHtml(_fill(html, theme_name))
        lay.addWidget(self.browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)


class InfoDialog(QDialog):
    def __init__(self, theme_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.resize(640, 640)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        logo = QLabel()
        pm = QPixmap(str(RESOURCES / "icon.png"))
        if not pm.isNull():
            logo.setPixmap(pm.scaled(96, 96, Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation))
        top.addWidget(logo)
        badge = theme.THEMES[theme_name]["badge"]
        title = QLabel(f"<div style='font-size:24px; font-weight:bold'>{APP_NAME}</div>"
                       f"<div style='font-size:15px'>Version {VERSION}</div>"
                       f"<div style='color:{badge}; font-weight:bold; letter-spacing:1px'>"
                       f"{STATUS.upper()} VERSION</div>"
                       f"<div>Idea and packer by {AUTHOR}</div>")
        title.setTextFormat(Qt.TextFormat.RichText)
        top.addWidget(title, 1)
        lay.addLayout(top)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        html = (RESOURCES / "info.html").read_text(encoding="utf-8")
        self.browser.setHtml(_fill(html, theme_name))
        lay.addWidget(self.browser, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
