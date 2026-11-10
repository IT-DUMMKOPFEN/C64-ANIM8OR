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


# DELTA and HUFF (mode "delta_bw", "huff_colour" ...), measured on the emulated
# C64 (NNLS). Features: 1, spans, colour bytes, character bytes, fills, cells,
# cells of the last frame (replay), bytes, HUFF nibbles.
DH_MODEL = {
    "delta_bw": [
        584.53,
        160.14,
        0.0,
        0.0,
        0.0,
        6.47,
        19.96,
        61.34,
        0.0
    ],
    "delta_quarter": [
        1193.68,
        157.21,
        0.0,
        0.0,
        0.0,
        0.0,
        16.75,
        48.34,
        0.0
    ],
    "delta_colour": [
        1238.11,
        188.03,
        0.0,
        0.0,
        0.0,
        0.0,
        17.17,
        42.02,
        0.0
    ],
    "delta_petscii": [
        989.12,
        285.4,
        43.55,
        47.39,
        0.0,
        0.0,
        16.88,
        0.0,
        0.0
    ],
    "delta_petscii_mono": [
        602.92,
        330.97,
        0.0,
        9.2,
        0.0,
        7.31,
        16.63,
        0.0,
        0.0
    ],
    "huff_bw": [616.97, 175.91, 0.0, 0.0, 0.0, 8.66, 19.9, 30.25, 83.91],
    "huff_quarter": [1278.19, 162.52, 0.0, 0.0, 0.0, 0.0, 16.82, 39.07, 75.76],
    "huff_colour": [1073.42, 176.52, 0.0, 0.0, 0.0, 0.0, 16.99, 0.0, 100.63],
    "huff_petscii": [1163.64, 174.4, 0.0, 10.57, 0.0, 0.0, 17.0, 0.0, 94.99],
    "huff_petscii_mono": [789.65, 324.1, 0.0, 9.6, 0.0, 5.8, 16.62, 0.0, 71.38]
}
DH_MARGIN = {"delta": 1.15, "huff": 1.12}      # the fit's largest errors


def frame_cycles(info, prev_new: int, mode: str) -> float:
    if mode.startswith(("delta_", "huff_")):
        c = DH_MODEL[mode]
        t, sp, cells, pb, cb, cs, fills, nbytes = info[:8]
        bits = info[8] if len(info) > 8 else 0
        x = (1, sp, pb - cb, cb, fills, cells, prev_new, nbytes, bits)
        cyc = sum(a * b for a, b in zip(c, x)) * DH_MARGIN[mode.split("_")[0]]
        if mode.endswith("_petscii"):
            cyc += 80 * cs + 28 * (pb - cb)       # the colour RAM in the interrupt
        return cyc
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
        if self._disk and self._starved > 0.05:
            return (f"⚠ The disk is too slow for this: {self.late} of {self.frames} frames "
                    f"come late (up to {self.max_late:.1f} s) - the loader reads about "
                    "1.2 KB per second. Lower the frame rate, use full blocks or ACX, "
                    "or the flicker filter.")
        return (f"⚠ The C64 is too slow for this: {self.late} of {self.frames} frames come "
                f"late (up to {self.max_late:.1f} s). Lower the frame rate"
                + (" or the sound rate" if self._sound else "")
                + (", or raise the PETSCII stability." if self._mode == "petscii"
                   else ", or use the flicker filter." if self._mode.startswith("turbo")
                   else ", or use DELTA or TURBO." if self._mode.startswith("huff")
                   else ", or use the TURBO packer."))

    _sound: bool = False
    _mode: str = ""
    _disk: bool = False
    _starved: float = 0.0


def frame_bytes(info, mode: str) -> int:
    """Bytes of a written frame in the data stream."""
    if mode.startswith(("turbo", "delta_", "huff_")):
        return info[7]
    return math.ceil(info[7] / 8) + 2              # ACX: its bits (+ the frame header)


def check(frame_info: list, mode: str, fps: int, period: int | None = None,
          disk: tuple[float, int, int, float] | None = None) -> SpeedReport:
    """frame_info: CrunchStats.frame_info of the ACX data (written frames in order).

    disk: the D64 version (bytes per second of the loader, bytes in the ring
    buffer, bytes loaded before the film starts, C64 cycles per loaded byte).
    A frame can only be drawn when its bytes are in the buffer; the C64 also
    pays for every byte it receives."""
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
    if disk:
        cap, ring, have, per_byte = disk
        # the loader runs while the C64 does not draw: bytes per raster frame
        rate = min(cap / 50.0, avail / per_byte)
        used = 0                                   # bytes taken out of the buffer
        loaded = float(have)                       # bytes put into the buffer
        free = 0.0                                 # raster frame the C64 is free from
    starved = 0.0
    for i, info in enumerate(frame_info):
        cyc = frame_cycles(info, prev_new, mode) * MARGIN
        start = max(done_prev, shown_prev) if i else 0.0
        if disk:
            nb = frame_bytes(info, mode)
            if start > free:
                loaded = min(loaded + (start - free) * rate, used + ring)
            want = used + nb + 512                 # the player waits for 2 more pages
            if loaded < want:                      # wait for the disk
                wait = (want - loaded) / rate
                starved += wait
                start += wait
                loaded = want
            used += nb
        busy += cyc
        dur = cyc / avail                          # raster frames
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
        if disk:
            free = done
        t_tick += info[0]
        prev_new = info[2] if mode.startswith(("delta_", "huff_")) else \
            0 if turbo else info[5] + info[6]
    total = max(1.0, t_tick * per_tick)
    r = SpeedReport(len(frame_info), late, max_late, end_late, min(1.0, busy / (total * avail)))
    r._sound = bool(period)
    r._mode = mode
    r._disk = disk is not None
    r._starved = starved / 50.0
    return r


for _p in ("delta", "huff"):
    DH_MODEL[f"{_p}_grey"] = DH_MODEL[f"{_p}_colour"]
