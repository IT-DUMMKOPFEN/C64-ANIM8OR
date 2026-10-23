"""Day and night theme. The night theme uses the C64 start-screen colours."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette

# C64 palette ("Pepto")
C64_BLACK = "#000000"
C64_WHITE = "#ffffff"
C64_BLUE = "#352879"
C64_LIGHT_BLUE = "#6c5eb5"

THEMES = {
    "day": {
        "bg": "#eef0f5", "panel": "#ffffff", "panel_border": "#d3d6e0",
        "text": "#1c1d26", "muted": "#5d6070", "accent": C64_BLUE,
        "accent_text": "#ffffff", "accent_hover": "#46379a", "input": "#ffffff",
        "input_border": "#b9bdcc", "groove": "#d3d6e0", "screen_border": "#1c1d26",
        "ok": "#2e8b57", "warn": "#c77700", "bad": "#c62828", "badge": "#c77700",
        "link": C64_BLUE,
    },
    "night": {
        "bg": C64_BLUE, "panel": "#2b2066", "panel_border": C64_LIGHT_BLUE,
        "text": "#d6d1ff", "muted": "#a59de6", "accent": C64_LIGHT_BLUE,
        "accent_text": "#ffffff", "accent_hover": "#7d70c8", "input": "#241a58",
        "input_border": C64_LIGHT_BLUE, "groove": "#4b3e9a", "screen_border": C64_LIGHT_BLUE,
        "ok": "#7ee2a8", "warn": "#ffd166", "bad": "#ff8a80", "badge": "#ffd166",
        "link": "#ffffff",
    },
}


def palette(name: str) -> QPalette:
    t = THEMES[name]
    p = QPalette()
    p.setColor(QPalette.ColorRole.Window, QColor(t["bg"]))
    p.setColor(QPalette.ColorRole.WindowText, QColor(t["text"]))
    p.setColor(QPalette.ColorRole.Base, QColor(t["input"]))
    p.setColor(QPalette.ColorRole.AlternateBase, QColor(t["panel"]))
    p.setColor(QPalette.ColorRole.Text, QColor(t["text"]))
    p.setColor(QPalette.ColorRole.Button, QColor(t["panel"]))
    p.setColor(QPalette.ColorRole.ButtonText, QColor(t["text"]))
    p.setColor(QPalette.ColorRole.Highlight, QColor(t["accent"]))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor(t["accent_text"]))
    p.setColor(QPalette.ColorRole.ToolTipBase, QColor(t["panel"]))
    p.setColor(QPalette.ColorRole.ToolTipText, QColor(t["text"]))
    p.setColor(QPalette.ColorRole.Link, QColor(t["link"]))
    p.setColor(QPalette.ColorRole.PlaceholderText, QColor(t["muted"]))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(t["muted"]))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(t["muted"]))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(t["muted"]))
    return p


def stylesheet(name: str) -> str:
    t = THEMES[name]
    return f"""
QWidget {{ color: {t['text']}; font-size: 13px; }}
QMainWindow, QDialog {{ background: {t['bg']}; }}
QToolBar {{ background: {t['bg']}; border: none; spacing: 6px; padding: 6px; }}
QToolBar QToolButton {{ background: {t['panel']}; border: 1px solid {t['panel_border']};
    border-radius: 6px; padding: 5px 12px; }}
QToolBar QToolButton:hover {{ border-color: {t['accent']}; }}
QToolBar QToolButton:checked {{ background: {t['accent']}; color: {t['accent_text']}; }}
QMenuBar {{ background: {t['bg']}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {t['accent']}; color: {t['accent_text']}; }}
QMenu {{ background: {t['panel']}; border: 1px solid {t['panel_border']}; }}
QGroupBox {{ background: {t['panel']}; border: 1px solid {t['panel_border']}; border-radius: 8px;
    margin-top: 14px; padding: 10px 8px 8px 8px; font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px;
    color: {t['accent'] if name == 'day' else t['text']}; }}
QGroupBox QLabel, QGroupBox QCheckBox {{ font-weight: normal; }}
QFrame#pane {{ background: {t['panel']}; border: 1px solid {t['panel_border']}; border-radius: 8px; }}
QLabel#paneTitle {{ font-weight: bold; letter-spacing: 1px; color: {t['accent'] if name == 'day' else t['text']}; }}
QLabel#muted, QLabel#paneInfo {{ color: {t['muted']}; }}
QLabel#badge {{ color: {t['badge']}; font-weight: bold; letter-spacing: 1px; }}
QLabel#warning {{ color: {t['warn']}; }}
QLabel#memState[state="ok"] {{ color: {t['ok']}; font-weight: bold; }}
QLabel#memState[state="warn"] {{ color: {t['warn']}; font-weight: bold; }}
QLabel#memState[state="bad"] {{ color: {t['bad']}; font-weight: bold; }}
QPushButton, QToolButton#fitButton {{ background: {t['panel']}; border: 1px solid {t['input_border']};
    border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover, QToolButton#fitButton:hover {{ border-color: {t['accent']}; }}
QPushButton:disabled {{ color: {t['muted']}; border-color: {t['groove']}; }}
QPushButton#primary {{ background: {t['accent']}; color: {t['accent_text']}; border: none;
    font-weight: bold; padding: 8px 14px; }}
QPushButton#primary:hover {{ background: {t['accent_hover']}; }}
QPushButton#primary:disabled {{ background: {t['groove']}; color: {t['muted']}; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {t['input_border']};
    border-radius: 3px; background: {t['input']}; }}
QCheckBox::indicator:checked {{ background: {t['accent']}; border-color: {t['accent']}; }}
QCheckBox::indicator:disabled {{ border-color: {t['groove']}; }}
QSlider::groove:horizontal {{ height: 4px; background: {t['groove']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {t['accent']}; width: 14px; height: 14px;
    margin: -6px 0; border-radius: 7px; border: 2px solid {t['panel']}; }}
QSlider::handle:horizontal:disabled {{ background: {t['groove']}; }}
QProgressBar {{ background: {t['input']}; border: 1px solid {t['input_border']}; border-radius: 4px;
    text-align: center; height: 16px; }}
QProgressBar[state="ok"]::chunk {{ background: {t['ok']}; border-radius: 3px; }}
QProgressBar[state="warn"]::chunk {{ background: {t['warn']}; border-radius: 3px; }}
QProgressBar[state="bad"]::chunk {{ background: {t['bad']}; border-radius: 3px; }}
QStatusBar {{ background: {t['panel']}; border-top: 1px solid {t['panel_border']}; }}
QStatusBar::item {{ border: none; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QTextBrowser {{ background: {t['panel']}; border: 1px solid {t['panel_border']}; border-radius: 8px;
    padding: 8px; }}
QToolTip {{ background: {t['panel']}; color: {t['text']}; border: 1px solid {t['panel_border']}; }}
"""


def html_colours(name: str) -> dict:
    return THEMES[name]
