"""Import of GIF animations and videos (MP4 and everything else FFmpeg reads).

Every source frame is reduced right away to what the converter needs:
    * the mean colour of the 40 x 25 C64 cells (after the 4:3 centre crop)
    * the same at 80 x 50 points, for the quarter-block quality
    * a small preview picture
plus the time at which the frame appears. Sampling for the chosen frame rate
happens later and is exact: for a time t the frame that is visible at t is
used.

GIF frames are always kept. From videos only the frames that are visible at
some multiple of 1/25 s are kept - enough for every frame rate up to 25 fps,
and much less memory for 50/60 fps videos.
"""

from __future__ import annotations

import bisect
import io
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from PIL import Image

from .imageproc import fit_to_c64, geometry_mode

GRID_FPS = 25                 # highest frame rate the app offers
MAX_SECONDS = 600             # import at most 10 minutes
GIF_MIN_DELAY_MS = 20         # shorter GIF delays are shown as 100 ms (like browsers)
EPS = 1e-6

ProgressFn = Optional[Callable[[float], None]]      # 0.0 .. 1.0
CancelFn = Optional[Callable[[], bool]]


class ImportCancelled(Exception):
    pass


class ImportError_(Exception):
    """The file cannot be imported (message is shown to the user)."""


@dataclass
class SourceClip:
    path: str
    kind: str                         # "GIF" or "Video"
    width: int
    height: int
    geometry: str                     # "native", "scaled" or "crop"
    source_frames: int                # frames read from the file
    source_fps: float                 # approximate frame rate of the file
    duration: float = 0.0             # seconds
    truncated: bool = False           # longer than MAX_SECONDS
    has_audio: bool = False           # the file has a sound track
    starts: list = field(default_factory=list)      # start time of each kept frame
    cells_list: list = field(default_factory=list)  # (25, 40, 3) uint8 per kept frame
    fine_list: list = field(default_factory=list)   # (50, 80, 3) uint8 per kept frame
    previews: list = field(default_factory=list)    # encoded preview picture per kept frame
    cells: np.ndarray | None = None                 # stacked cells (K, 25, 40, 3)
    fine: np.ndarray | None = None                  # stacked points (K, 50, 80, 3)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def kept_frames(self) -> int:
        return len(self.starts)

    def finalize(self) -> None:
        if self.cells_list:
            self.cells = np.stack(self.cells_list)
            self.fine = np.stack(self.fine_list)
        else:
            self.cells = np.zeros((0, 25, 40, 3), np.uint8)
            self.fine = np.zeros((0, 50, 80, 3), np.uint8)
        self.cells_list = []
        self.fine_list = []

    def frame_at(self, t: float) -> int:
        """Index of the kept frame that is visible at time t (seconds)."""
        i = bisect.bisect_right(self.starts, t + EPS) - 1
        return min(max(i, 0), len(self.starts) - 1)

    def sample(self, fps: int, start: float, end: float) -> np.ndarray:
        """Kept-frame indices for an animation with `fps` frames/s from start to end."""
        start = max(0.0, start)
        end = min(self.duration, end)
        n = max(0, math.ceil((end - start) * fps - EPS))
        return np.array([self.frame_at(start + k / fps) for k in range(n)], dtype=np.int32)

    def preview_image(self, i: int) -> Image.Image:
        return Image.open(io.BytesIO(self.previews[i])).convert("RGB")


class _Builder:
    """Collects frames: converts them to cells/preview and stores their start times."""

    def __init__(self, clip: SourceClip, keep_all: bool):
        self.clip = clip
        self.keep_all = keep_all

    def add(self, start: float, end: float, get_image: Callable[[], Image.Image]) -> None:
        if end <= start:
            return
        if not self.keep_all:
            g0 = math.ceil(start * GRID_FPS - EPS)
            g1 = math.ceil(end * GRID_FPS - EPS)
            if g1 <= g0 and self.clip.starts:      # never visible on the 1/25 s grid
                return
        cells, fine, preview = fit_to_c64(get_image())
        buf = io.BytesIO()
        if self.clip.geometry == "native":
            preview_small = Image.fromarray(cells, "RGB")
            preview_small.save(buf, "PNG")           # pixel art: keep it sharp
        else:
            preview.save(buf, "JPEG", quality=88)
        self.clip.starts.append(start)
        self.clip.cells_list.append(cells)
        self.clip.fine_list.append(fine)
        self.clip.previews.append(buf.getvalue())
        self.clip.duration = end


def load(path: str, progress: ProgressFn = None, cancel: CancelFn = None) -> SourceClip:
    """Import a GIF or a video file."""
    if not os.path.isfile(path):
        raise ImportError_(f"File not found: {path}")
    with open(path, "rb") as f:
        magic = f.read(6)
    if magic[:4] == b"GIF8":
        return _load_gif(path, progress, cancel)
    return _load_video(path, progress, cancel)


def _check_cancel(cancel: CancelFn) -> None:
    if cancel is not None and cancel():
        raise ImportCancelled()


def _load_gif(path: str, progress: ProgressFn, cancel: CancelFn) -> SourceClip:
    try:
        im = Image.open(path)
    except Exception as e:  # noqa: BLE001
        raise ImportError_(f"Cannot read the GIF: {e}") from e
    try:
        n = getattr(im, "n_frames", 1)
        w, h = im.size
        clip = SourceClip(path=path, kind="GIF", width=w, height=h,
                          geometry=geometry_mode(w, h), source_frames=n, source_fps=0.0)
        b = _Builder(clip, keep_all=True)
        t_ms = 0
        for i in range(n):
            _check_cancel(cancel)
            im.seek(i)
            d = im.info.get("duration") or 0
            if d < GIF_MIN_DELAY_MS:
                d = 100
            if t_ms / 1000.0 >= MAX_SECONDS:
                clip.truncated = True
                break
            frame = im.convert("RGB")
            b.add(t_ms / 1000.0, (t_ms + d) / 1000.0, lambda f=frame: f)
            t_ms += d
            if progress:
                progress((i + 1) / n)
    finally:
        im.close()
    clip.source_fps = len(clip.starts) / clip.duration if clip.duration else 0.0
    clip.finalize()
    if clip.kept_frames == 0:
        raise ImportError_("The GIF contains no frames.")
    return clip


def _load_video(path: str, progress: ProgressFn, cancel: CancelFn) -> SourceClip:
    try:
        import av  # PyAV, bundles FFmpeg (LGPL)
    except ImportError as e:  # pragma: no cover - only without PyAV installed
        raise ImportError_("Video import needs PyAV (pip install av).") from e
    try:
        container = av.open(path)
    except Exception as e:  # noqa: BLE001
        raise ImportError_(f"Cannot open the file as a video or GIF: {e}") from e
    with container:
        if not container.streams.video:
            raise ImportError_("The file contains no video stream.")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or stream.guessed_rate or 25)
        w = stream.codec_context.width
        h = stream.codec_context.height
        total = None
        if container.duration:
            total = container.duration / 1_000_000
        elif stream.duration and stream.time_base:
            total = float(stream.duration * stream.time_base)
        clip = SourceClip(path=path, kind="Video", width=w, height=h,
                          geometry=geometry_mode(w, h), source_frames=0, source_fps=rate,
                          has_audio=bool(container.streams.audio))
        b = _Builder(clip, keep_all=False)
        prev = None
        prev_t = 0.0
        t0 = None
        count = 0
        try:
            for frame in container.decode(stream):
                _check_cancel(cancel)
                t = frame.time
                if t is None:
                    t = count / rate
                if t0 is None:
                    t0 = t
                t -= t0
                count += 1
                if prev is not None:
                    if t <= prev_t:          # out-of-order or duplicate timestamp
                        continue
                    b.add(prev_t, t, lambda f=prev: f.to_image())
                if t >= MAX_SECONDS:
                    clip.truncated = True
                    prev = None
                    break
                prev, prev_t = frame, t
                if progress and total:
                    progress(min(1.0, t / min(total, MAX_SECONDS)))
        except av.error.FFmpegError as e:  # damaged end of file: keep what we have
            if not clip.starts and prev is None:
                raise ImportError_(f"Cannot decode the video: {e}") from e
        if prev is not None:
            b.add(prev_t, prev_t + 1.0 / rate, lambda f=prev: f.to_image())
        clip.source_frames = count
    clip.finalize()
    if clip.kept_frames == 0:
        raise ImportError_("No frames could be read from the video.")
    if progress:
        progress(1.0)
    return clip


# ---------------------------------------------------------------------------
# full resolution (320 x 200) for PETSCII
# ---------------------------------------------------------------------------

FULL_W, FULL_H = 320, 200


def fit_full(img: Image.Image) -> np.ndarray:
    """The same area as fit_to_c64, at 320 x 200 pixels: (200, 320, 3) uint8."""
    from .imageproc import crop_box_4_3
    img = img.convert("RGB")
    w, h = img.size
    mode = geometry_mode(w, h)
    if mode == "native":
        canvas = Image.new("RGB", (40, 25), (0, 0, 0))
        canvas.paste(img, ((40 - w) // 2, (25 - h) // 2))
        return np.asarray(canvas.resize((FULL_W, FULL_H), Image.NEAREST), np.uint8)
    if mode == "crop":
        img = img.crop(crop_box_4_3(w, h))
    return np.asarray(img.resize((FULL_W, FULL_H), Image.BOX), np.uint8)


def full_frames(clip: SourceClip, needed, cancel: CancelFn = None):
    """Yield (kept-frame index, (200, 320, 3) picture) for the sorted indices in
    `needed`, reading the file again (the import keeps only small pictures)."""
    want = sorted(set(int(i) for i in needed))
    if not want:
        return
    if clip.kind == "GIF":
        with Image.open(clip.path) as im:
            for i in want:
                _check_cancel(cancel)
                im.seek(i)
                yield i, fit_full(im.convert("RGB"))
        return
    import av
    starts = clip.starts
    pos = 0
    with av.open(clip.path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or stream.guessed_rate or 25)
        t0 = None
        count = 0
        for frame in container.decode(stream):
            _check_cancel(cancel)
            t = frame.time
            if t is None:
                t = count / rate
            if t0 is None:
                t0 = t
            t -= t0
            count += 1
            i = want[pos]
            if abs(t - starts[i]) < 1e-6 or t > starts[i] + 1e-6:
                if abs(t - starts[i]) < 1e-6:
                    yield i, fit_full(frame.to_image())
                    pos += 1
                else:                         # (should not happen) skip it
                    pos += 1
                if pos >= len(want):
                    return
