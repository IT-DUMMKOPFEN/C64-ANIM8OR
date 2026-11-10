"""Can the C64 keep up? A timing simulation of the ACX player.

The time the 6502 needs to decrunch a frame was measured on the emulated
player for hundreds of frames of real videos in every mode and fitted with
a linear model of the frame's tokens (mean error 3 %). The simulation then
plays the film on the C64's clock (its constants were tuned so that it
agrees with the emulated C64 - bad lines included - on 13 test films):

    * a PAL video frame (raster IRQ) has 19656 cycles; the bad lines take
      about 1000 of them, the raster interrupt about 120
    * with sound, the sample NMI takes about 70 cycles per sample
    * frame f can be drawn when frame f-1 is on screen (double buffering);
      it is shown at the first interrupt at or after its tick, but not
      before it is ready (a late frame is shown at once and the next ones
      catch up)

The result says how many frames come late and by how much.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

RASTER = 19656
BADLINES = 1000
IRQ = 120
NMI_PER_SAMPLE = 70
MARGIN = 1.0

# cycles = c0 + c_prev * PREV tokens + c_lit * LIT tokens + c_match * MATCH tokens
#        + c_move * MOVE tokens + c_litcell * literal cells + c_copy * copied cells
#        + c_replay * new cells of the frame before + c_bit * bits + c_span * (PREV tokens + 1)
MODEL = {
    "bit": (624.9, 0.0, 70.3, 220.6, 241.3, 18.5, 16.3, 17.3, 18.4, 370.8),     # bw, grey
    "byte": (724.8, 0.0, 143.1, 225.7, 301.4, 0.0, 16.7, 16.2, 12.8, 355.4),   # quarter, colour
    # PETSCII: 2000 cells (characters + colours); prev_new also pays for the
    # colour RAM update in the raster interrupt.
    "petscii": (1200.0, 0.0, 325.0, 305.0, 590.0, 0.0, 18.7, 26.0, 0.0, 590.0),
}


# TURBO (mode "turbo_bw" ...): cycles = c0 + c_span * spans + c_cells * data bytes
# of black/white cells + c_byte * all bytes of the frame (measured, error < 2 %)
TURBO_MODEL = {
    "bw": (30.0, 9.5, 101.0, 53.5),
    "nibble": (65.0, 24.0, 0.0, 45.0),          # quarter, grey, colour
}


def frame_cycles(info, prev_new: int, mode: str) -> float:
    if mode == "turbo_petscii":
        # decoder (measured, error < 1 %) + the colour RAM update in the
        # interrupt: about 80 cycles per colour span and 14 per colour
        _, spans, _, payload, chars, col_spans, _, nbytes = info
        col = payload - chars
        return 393 + 105.6 * spans + 26.1 * col + 20.4 * nbytes \
            + 80 * col_spans + 28 * col
    if mode == "turbo_petscii_mono":
        _, spans, _, _, _, _, _, nbytes = info
        return 173 + 73.5 * spans + 20.9 * nbytes
    if mode.startswith("turbo"):
        c = TURBO_MODEL["bw" if mode == "turbo_bw" else "nibble"]
        _, spans, _, payload, _, _, _, nbytes = info
        return c[0] + c[1] * spans + c[2] * payload + c[3] * nbytes
    ticks, n_prev, n_lit, n_match, n_move, c_lit, c_copy, bits = info
    c = MODEL["petscii" if mode.startswith("petscii") else
              "byte" if mode in ("quarter", "colour") else "bit"]
    return (c[0] + c[1] * n_prev + c[2] * n_lit + c[3] * n_match + c[4] * n_move
            + c[5] * c_lit + c[6] * c_copy + c[7] * prev_new + c[8] * bits
            + c[9] * (n_prev + 1))


@dataclass
class SpeedReport:
    frames: int
    late: int                  # frames shown later than their tick
    max_late: float            # seconds
    end_late: float            # seconds behind at the end of the film
    load: float                # average share of the C64's time used for the picture

    @property
    def ok(self) -> bool:
        return self.max_late < 0.15 and self.end_late < 0.1

    def text(self) -> str:
        if self.ok:
            return f"✔ C64 speed: keeps up (uses about {self.load:.0%} of the time)"
        return (f"⚠ The C64 is too slow for this: {self.late} of {self.frames} frames come "
                f"late (up to {self.max_late:.1f} s). Lower the frame rate"
                + (" or the sound rate" if self._sound else "")
                + (", or raise the PETSCII stability." if self._mode == "petscii"
                   else ", or use the flicker filter." if self._mode.startswith("turbo")
                   else ", or use the TURBO packer."))

    _sound: bool = False
    _mode: str = ""


def check(frame_info: list, mode: str, fps: int, period: int | None = None) -> SpeedReport:
    """frame_info: CrunchStats.frame_info of the ACX data (written frames in order)."""
    avail = RASTER - BADLINES - IRQ
    if period:
        avail -= NMI_PER_SAMPLE * RASTER / period
    avail = max(avail, 1.0)
    per_tick = 50.0 / fps                          # raster frames per tick
    t_tick = 0                                     # tick of the current frame
    prev_new = 1000
    shown_prev = 0.0                               # raster frame when f-1 went on screen
    done_prev = 0.0                                # when f-1 was decrunched
    turbo = mode.startswith("turbo")
    late = 0
    max_late = 0.0
    end_late = 0.0
    busy = 0.0
    for i, info in enumerate(frame_info):
        cyc = frame_cycles(info, prev_new, mode) * MARGIN
        busy += cyc
        dur = cyc / avail                          # raster frames
        start = max(done_prev, shown_prev) if i else 0.0
        done = start + dur
        due = math.ceil(t_tick * per_tick - 1e-9)
        if i == 0:
            shown = 0.0                            # the clock starts with frame 1
        else:
            shown = max(due, math.ceil(done - 1e-9))
        lateness = (shown - due) / 50.0 if i else 0.0
        if lateness > 1e-9:
            late += 1
            max_late = max(max_late, lateness)
        end_late = lateness
        shown_prev, done_prev = shown, done
        t_tick += info[0]
        prev_new = 0 if turbo else info[5] + info[6]
    total = max(1.0, t_tick * per_tick)
    r = SpeedReport(len(frame_info), late, max_late, end_late, min(1.0, busy / (total * avail)))
    r._sound = bool(period)
    r._mode = mode
    return r
