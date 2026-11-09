"""Small reusable widgets."""

from __future__ import annotations

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QTextOption
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QSizePolicy, QSlider,
                               QVBoxLayout, QWidget)


def pil_to_qimage(img: Image.Image) -> QImage:
    img = img.convert("RGB")
    w, h = img.size
    data = img.tobytes("raw", "RGB")
    return QImage(data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def bits_to_qimage(bits: np.ndarray) -> QImage:
    """(25, 40) or (50, 80) array of 0/1 -> grey image of that size (black / white)."""
    arr = np.ascontiguousarray((bits.astype(np.uint8) * 255))
    h, w = arr.shape
    return QImage(arr.tobytes(), w, h, w, QImage.Format.Format_Grayscale8).copy()


def rgb_to_qimage(rgb: np.ndarray) -> QImage:
    """(h, w, 3) uint8 array -> RGB image of that size."""
    arr = np.ascontiguousarray(rgb.astype(np.uint8))
    h, w, _ = arr.shape
    return QImage(arr.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ScreenView(QWidget):
    """Shows a picture in a 4:3 area, like a C64 screen on a TV."""

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self._image: QImage | None = None
        self._placeholder = placeholder
        self._smooth = True
        self._border = QColor("#000000")
        self._text = QColor("#888888")
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_colours(self, border: str, text: str) -> None:
        self._border = QColor(border)
        self._text = QColor(text)
        self.update()

    def set_image(self, image: QImage | None, smooth: bool = True) -> None:
        self._image = image
        self._smooth = smooth
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def screen_rect(self) -> QRectF:
        w, h = self.width() - 2, self.height() - 2
        if w * 3 > h * 4:
            sw, sh = h * 4 / 3, h
        else:
            sw, sh = w, w * 3 / 4
        return QRectF((self.width() - sw) / 2, (self.height() - sh) / 2, sw, sh)

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        p = QPainter(self)
        r = self.screen_rect()
        p.fillRect(r, QColor("#000000"))
        if self._image is not None and not self._image.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._smooth)
            p.drawImage(r, self._image)
        elif self._placeholder:
            p.setPen(self._text)
            opt = QTextOption(Qt.AlignmentFlag.AlignCenter)
            opt.setWrapMode(QTextOption.WrapMode.WordWrap)
            p.drawText(r.adjusted(16, 16, -16, -16), self._placeholder, opt)
        pen = QPen(self._border)
        pen.setWidth(2)
        p.setPen(pen)
        p.drawRect(r)
        p.end()


class Pane(QFrame):
    """Titled frame with a ScreenView and an info line."""

    def __init__(self, title: str, placeholder: str, parent=None):
        super().__init__(parent)
        self.setObjectName("pane")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        self.title = QLabel(title)
        self.title.setObjectName("paneTitle")
        self.view = ScreenView(placeholder)
        self.info = QLabel("")
        self.info.setObjectName("paneInfo")
        self.info.setWordWrap(True)
        lay.addWidget(self.title)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.info)


class LabeledSlider(QWidget):
    """Name, slider and the current value; `scale` turns the int slider value into the shown value."""

    valueChanged = Signal(int)

    def __init__(self, name: str, lo: int, hi: int, value: int, fmt: str = "{:d}",
                 scale: float = 1.0, tooltip: str = "", parent=None):
        super().__init__(parent)
        self._fmt = fmt
        self._scale = scale
        self._default = value
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        top = QHBoxLayout()
        self.name = QLabel(name)
        self.value_label = QLabel()
        self.value_label.setObjectName("muted")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.name)
        top.addStretch(1)
        top.addWidget(self.value_label)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(lo, hi)
        self.slider.setValue(value)
        self.slider.valueChanged.connect(self._changed)
        lay.addLayout(top)
        lay.addWidget(self.slider)
        if tooltip:
            self.setToolTip(tooltip)
        self._update_label(value)

    def _update_label(self, v: int) -> None:
        shown = v * self._scale if self._scale != 1.0 else v
        self.value_label.setText(self._fmt.format(shown))

    def _changed(self, v: int) -> None:
        self._update_label(v)
        self.valueChanged.emit(v)

    def value(self) -> int:
        return self.slider.value()

    def setValue(self, v: int) -> None:  # noqa: N802 (Qt style)
        self.slider.setValue(int(v))
        self._update_label(int(v))

    def reset(self) -> None:
        self.setValue(self._default)

    def set_value_text(self, text: str) -> None:
        self.value_label.setText(text)
