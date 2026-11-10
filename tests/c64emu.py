"""A minimal C64 for the tests: a 6502 (py65) plus a simulated raster interrupt.

Loads a .prg, starts it with SYS 2061 and triggers the IRQ once per PAL video
frame (19656 cycles). Records which screen is visible after every interrupt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from py65.devices.mpu6502 import MPU

CYCLES_PER_FRAME = 19656
RASTER_IRQ_OFFSET = 251 * 63          # the players' IRQ line within a video frame
# Bad lines: the VIC-II stops the CPU for about 40 cycles on every 8th line of
# the 25 text rows (lines $33, $3b, ... with YSCROLL = 3).
BADLINES = [(0x33 + 8 * i) * 63 for i in range(25)]
BADLINE_STEAL = 40
INTERRUPT_CYCLES = 7


class VicTiming:
    """Adds the cycles the VIC-II steals on bad lines to the CPU's cycle count."""

    def __init__(self, m):
        self.m = m
        self.frame = 0
        self.i = 0
        self.next = BADLINES[0]

    def step(self):
        m = self.m
        while m.processorCycles >= self.next:
            m.processorCycles += BADLINE_STEAL
            self.i += 1
            if self.i == len(BADLINES):
                self.i = 0
                self.frame += 1
            self.next = self.frame * CYCLES_PER_FRAME + BADLINES[self.i]
KERNAL_IRQ_EXIT = 0xEA81
SCREEN_A, SCREEN_B = 0x0400, 0x0C00


@dataclass
class RunResult:
    irqs: int
    switches: list = field(default_factory=list)      # IRQ number of every screen switch
    shown: list = field(default_factory=list)         # visible screen after every switch
    visible_changed_midframe: int = 0                 # writes into the visible screen
    border: int = -1
    background: int = -1
    colour_ram: bytes = b""


def run(prg: bytes, irqs: int) -> RunResult:
    m = MPU()
    mem = m.memory
    load = prg[0] | prg[1] << 8
    mem[load:load + len(prg) - 2] = list(prg[2:])
    mem[KERNAL_IRQ_EXIT:KERNAL_IRQ_EXIT + 6] = [0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40]  # PLA TAY PLA TAX PLA RTI
    m.pc = sys_address(prg)
    m.sp = 0xFF

    def visible() -> list:
        base = SCREEN_A if mem[0xD018] == 0x14 else SCREEN_B
        return mem[base:base + 1000]

    def push(v: int) -> None:
        mem[0x100 + m.sp] = v & 0xFF
        m.sp = (m.sp - 1) & 0xFF

    res = RunResult(irqs=irqs)
    next_irq = CYCLES_PER_FRAME
    check_at = next_irq - CYCLES_PER_FRAME // 2
    last_visible = None
    n = 0
    while n < irqs:
        m.step()
        if last_visible is not None and m.processorCycles >= check_at:
            check_at += CYCLES_PER_FRAME
            if visible() != last_visible:
                res.visible_changed_midframe += 1
        if m.processorCycles >= next_irq and not (m.p & 0x04):
            next_irq += CYCLES_PER_FRAME
            n += 1
            push(m.pc >> 8)
            push(m.pc)
            push(m.p & ~0x10)
            m.p |= 0x04
            push(m.a)
            push(m.x)
            push(m.y)
            m.pc = mem[0x314] | mem[0x315] << 8
            before = mem[0xD018]
            while m.pc != KERNAL_IRQ_EXIT:
                m.step()
            last_visible = visible()
            if mem[0xD018] != before:
                res.switches.append(n)
                res.shown.append(bytes(last_visible))
    res.border = mem[0xD020]
    res.background = mem[0xD021]
    res.colour_ram = bytes(mem[0xD800:0xD800 + 1000])
    return res


# ---------------------------------------------------------------------------
# A slightly more complete C64 for the ACX players (bitmap modes, the
# keyboard question at the end).
# ---------------------------------------------------------------------------

# $d018 value -> screen address (text players: VIC bank 0, bitmap players: bank 3)
D018_SCREENS = {0x14: 0x0400, 0x34: 0x0C00, 0x16: 0x0400, 0x36: 0x0C00, 0x08: 0xC000, 0x18: 0xC400}


def sys_address(prg: bytes) -> int:
    """The address in the BASIC line 'nnnn SYS xxxx' at the start of a .prg."""
    body = prg[2 + 5:2 + 12]
    digits = bytes(b for b in body if 0x30 <= b <= 0x39)
    return int(digits.decode())


@dataclass
class AcxRun:
    colours: list = field(default_factory=list)       # colour RAM after every switch
    irqs: int = 0
    switches: list = field(default_factory=list)      # IRQ number of every screen switch
    shown: list = field(default_factory=list)         # visible screen after every switch
    visible_changed_midframe: int = 0
    question_at: int = -1                             # cycle when the question appeared
    question_text: bytes = b""
    restarted: bool = False
    reset: bool = False
    d011: int = 0
    d018: int = 0
    d021: int = 0
    dd00: int = 0


def run_acx(prg: bytes, irqs: int, key: str | None = None) -> AcxRun:
    """Run an ACX player for `irqs` raster interrupts.

    key: None (nobody presses a key), "y" or "n" - pressed when the question
    "PLAY AGAIN? (Y/N)" is on the screen. Stops after the answer.
    """
    from py65.memory import ObservableMemory

    rom_hi = bytearray(0x2000)                       # KERNAL ROM as the CPU sees it
    rom_hi[KERNAL_IRQ_EXIT - 0xE000:KERNAL_IRQ_EXIT - 0xE000 + 6] = \
        bytes([0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40])
    rom_hi[0x1FFC:0x1FFE] = bytes([0x00, 0xFC])      # reset vector -> $fc00 (marker)
    ram_hi = bytearray(0x2000)
    state = {"key": None, "dc00": 0xFF}
    mem = ObservableMemory()

    def read_hi(addr):
        return rom_hi[addr - 0xE000]

    def write_hi(addr, value):
        ram_hi[addr - 0xE000] = value
        return None

    def read_dc01(addr):
        col = state["dc00"]
        k = state["key"]
        v = 0xFF
        if k == "y" and not col & 0x08:
            v &= ~0x02
        if k == "n" and not col & 0x10:
            v &= ~0x80
        return v

    def write_dc00(addr, value):
        state["dc00"] = value
        return None

    mem.subscribe_to_read(range(0xE000, 0x10000), read_hi)
    mem.subscribe_to_write(range(0xE000, 0x10000), write_hi)
    mem.subscribe_to_read([0xDC01], read_dc01)
    mem.subscribe_to_write([0xDC00], write_dc00)
    m = MPU(memory=mem)
    load = prg[0] | prg[1] << 8
    for i, b in enumerate(prg[2:]):
        mem[load + i] = b
    m.pc = sys_address(prg)
    start_pc = m.pc
    m.sp = 0xFF
    raw = mem._subject                              # direct access, no callbacks

    def visible():
        base = D018_SCREENS.get(raw[0xD018])
        return bytes(raw[base:base + 1000]) if base is not None else b""

    def push(v):
        raw[0x100 + m.sp] = v & 0xFF
        m.sp = (m.sp - 1) & 0xFF

    res = AcxRun()
    next_irq = RASTER_IRQ_OFFSET
    vic = VicTiming(m)
    check_at = next_irq - CYCLES_PER_FRAME // 2
    last_visible = None
    q_addr = 0x0400 + 12 * 40 + 11
    while res.irqs < irqs:
        m.step()
        vic.step()
        if m.pc == 0xFC00:
            res.reset = True
            break
        if m.pc == start_pc and res.question_at >= 0:
            res.restarted = True
            break
        if last_visible is not None and m.processorCycles >= check_at:
            check_at += CYCLES_PER_FRAME
            if visible() != last_visible and res.question_at < 0:
                res.visible_changed_midframe += 1
        if res.question_at < 0 and raw[0xD01A] == 0 and raw[q_addr] == 0x10 \
                and raw[0xD018] == 0x14 and res.switches:
            res.question_at = m.processorCycles
            res.question_text = bytes(raw[q_addr:q_addr + 17])
        if res.question_at >= 0 and key and m.processorCycles > res.question_at + 50000:
            state["key"] = key
        if m.processorCycles >= next_irq:
            next_irq += CYCLES_PER_FRAME
            if m.p & 0x04 or raw[0xD01A] == 0:
                if raw[0xD01A] == 0 and res.question_at >= 0:
                    res.irqs += 1                    # count time while waiting for a key
                continue
            res.irqs += 1
            push(m.pc >> 8)
            push(m.pc)
            push(m.p & ~0x10)
            m.p |= 0x04
            push(m.a)
            push(m.x)
            push(m.y)
            m.pc = raw[0x314] | raw[0x315] << 8
            m.processorCycles += INTERRUPT_CYCLES
            before = raw[0xD018]
            while m.pc != KERNAL_IRQ_EXIT:
                m.step()
                vic.step()
            last_visible = visible()
            if raw[0xD018] != before:
                res.switches.append(res.irqs)
                res.shown.append(last_visible)
                res.colours.append(bytes(v & 15 for v in raw[0xD800:0xD800 + 1000]))
    res.d011 = raw[0xD011]
    res.d018 = raw[0xD018]
    res.d021 = raw[0xD021]
    res.dd00 = raw[0xDD00]
    return res


# ---------------------------------------------------------------------------
# A C64 with an EasyFlash cartridge: banking, Ultimax boot, CIA 2 timer NMI.
# ---------------------------------------------------------------------------

@dataclass
class EfRun:
    irqs: int = 0
    switches: list = field(default_factory=list)      # (cycle, IRQ number)
    shown: list = field(default_factory=list)
    d418: list = field(default_factory=list)          # (cycle, value) of every write
    colours: list = field(default_factory=list)       # colour RAM at every switch
    d404: list = field(default_factory=list)          # writes to voice 1 control
    nmis: int = 0
    question_at: int = -1
    question_text: bytes = b""
    restarted: bool = False
    reset: bool = False
    cart_off: bool = False
    visible_changed_midframe: int = 0


def run_ef(crt: bytes, irqs: int, sid: str = "8580", key: str | None = None, max_cycles: int | None = None) -> EfRun:
    """Plug the cartridge in and switch on. Stops after `irqs` raster IRQs
    (or the answer to the question at the end)."""
    from py65.memory import ObservableMemory

    from anim8or.core.easyflash import read_crt

    chips = read_crt(crt)
    kernal = bytearray(0x2000)
    kernal[KERNAL_IRQ_EXIT - 0xE000:KERNAL_IRQ_EXIT - 0xE000 + 6] = \
        bytes([0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40])
    kernal[0x1E43:0x1E47] = bytes([0x78, 0x6C, 0x18, 0x03])   # $fe43: SEI, JMP ($0318)
    kernal[0x1FFA:0x1FFC] = bytes([0x43, 0xFE])                # NMI vector
    kernal[0x1FFC:0x1FFE] = bytes([0x00, 0xFC])                # reset -> marker $fc00
    st = {"bank": 0, "mode": 5, "key": None, "dc00": 0xFF, "t_latch": 0,
          "t_on": False, "nmi_en": False, "nmi_ack": True, "t_next": 0}
    mem = ObservableMemory()
    raw = mem._subject
    empty = bytes([0xFF]) * 0x2000

    def roml(a):
        if st["mode"] == 5 or (st["mode"] in (6, 7) and (raw[1] & 3) == 3):
            return chips.get((st["bank"], 0x8000), empty)[a - 0x8000]
        return raw[a]

    def romh(a):
        if st["mode"] == 7 and (raw[1] & 2):
            return chips.get((st["bank"], 0xA000), empty)[a - 0xA000]
        return raw[a]

    def hi(a):
        if st["mode"] == 5:
            return chips.get((st["bank"], 0xA000), empty)[a - 0xE000]
        if raw[1] & 2:
            return kernal[a - 0xE000]
        return raw[a]

    def w_ef(a, v):
        if a == 0xDE00:
            st["bank"] = v & 0x3F
        elif a == 0xDE02:
            st["mode"] = v & 7
        return None

    def w_hi(a, v):
        raw[a] = v                                  # RAM under the ROM
        return None

    def w_rom_area(a, v):
        raw[a] = v
        return None

    def r_dc01(a):
        col = st["dc00"]
        k = st["key"]
        v = 0xFF
        if k == "y" and not col & 0x08:
            v &= ~0x02
        if k == "n" and not col & 0x10:
            v &= ~0x80
        return v

    def w_dc00(a, v):
        st["dc00"] = v
        return None

    def w_d418(a, v):
        res.d418.append((m.processorCycles, v))
        return None

    def w_dd(a, v):
        if a == 0xDD04:
            st["t_latch"] = (st["t_latch"] & 0xFF00) | v
        elif a == 0xDD05:
            st["t_latch"] = (st["t_latch"] & 0xFF) | v << 8
        elif a == 0xDD0D:
            if v & 0x80:
                st["nmi_en"] = st["nmi_en"] or bool(v & 1)
            elif v & 1:
                st["nmi_en"] = False
        elif a == 0xDD0E:
            if v & 1 and not st["t_on"]:
                st["t_next"] = m.processorCycles + st["t_latch"] + 1
            st["t_on"] = bool(v & 1)
        return None

    def r_dd0d(a):
        st["nmi_ack"] = True
        return 0

    mem.subscribe_to_read(range(0x8000, 0xA000), roml)
    mem.subscribe_to_read(range(0xA000, 0xC000), romh)
    mem.subscribe_to_read(range(0xE000, 0x10000), hi)
    mem.subscribe_to_write(range(0xE000, 0x10000), w_hi)
    mem.subscribe_to_write([0xDE00, 0xDE02], w_ef)
    mem.subscribe_to_read([0xDC01], r_dc01)
    mem.subscribe_to_write([0xDC00], w_dc00)
    mem.subscribe_to_write([0xD418], w_d418)
    mem.subscribe_to_write([0xDD04, 0xDD05, 0xDD0D, 0xDD0E], w_dd)
    mem.subscribe_to_read([0xDD0D], r_dd0d)

    def r_d012(a):                          # the raster line (63 cycles each)
        return (m.processorCycles // 63) % 312 & 0xFF

    def r_d41b(a):                          # SID detection: "6581" or "8580"
        return 3 if sid == "6581" else 2

    def w_d404(a, v):
        res.d404.append(v)
        return None

    mem.subscribe_to_write([0xD404], w_d404)
    mem.subscribe_to_read([0xD012], r_d012)
    mem.subscribe_to_read([0xD41B], r_d41b)
    m = MPU(memory=mem)
    res = EfRun()
    raw[1] = 0x37
    m.pc = hi(0xFFFC) | hi(0xFFFD) << 8
    m.sp = 0xFF

    def push(v):
        raw[0x100 + m.sp] = v & 0xFF
        m.sp = (m.sp - 1) & 0xFF

    def interrupt(vector_lo, vector_hi):
        push(m.pc >> 8)
        push(m.pc)
        push(m.p & ~0x10)
        m.p |= 0x04
        m.pc = hi(vector_lo) | hi(vector_hi) << 8
        m.processorCycles += INTERRUPT_CYCLES

    def visible():
        base = D018_SCREENS.get(raw[0xD018])
        return bytes(raw[base:base + 1000]) if base is not None else b""

    next_irq = RASTER_IRQ_OFFSET
    vic = VicTiming(m)
    q_addr = 0x0400 + 12 * 40 + 11
    in_irq = 0                                   # interrupt depth
    irq_at = 0
    irq_pending = False
    before = 0
    start_pc = None
    while res.irqs < irqs:
        if max_cycles and m.processorCycles > max_cycles:
            break
        m.step()
        vic.step()
        if m.pc == 0xFC00:
            res.reset = True
            res.cart_off = st["mode"] == 4
            break
        if start_pc is None and 0x0800 <= m.pc < 0x8000:
            start_pc = m.pc                         # the boot code jumps to "start"
        if m.pc == start_pc and res.question_at >= 0:
            res.restarted = True
            break
        # the sample timer
        if st["t_on"] and m.processorCycles >= st["t_next"]:
            st["t_next"] += st["t_latch"] + 1
            if st["nmi_en"] and st["nmi_ack"]:
                st["nmi_ack"] = False
                res.nmis += 1
                interrupt(0xFFFA, 0xFFFB)
        if in_irq and m.pc == KERNAL_IRQ_EXIT:
            in_irq -= 1                              # (interrupts may nest)
            if not in_irq and raw[0xD018] != before:
                res.switches.append((irq_at, res.irqs))     # (when the IRQ came)
                res.shown.append(visible())
                res.colours.append(bytes(v & 15 for v in raw[0xD800:0xD800 + 1000]))
        if res.question_at < 0 and raw[0xD01A] == 0 and raw[q_addr] == 0x10 \
                and raw[0xD018] == 0x14 and res.switches:
            res.question_at = m.processorCycles
            res.question_text = bytes(raw[q_addr:q_addr + 17])
        if res.question_at >= 0 and key and m.processorCycles > res.question_at + 50000:
            st["key"] = key
        if m.processorCycles >= next_irq:
            next_irq += CYCLES_PER_FRAME
            if res.question_at >= 0:
                res.irqs += 1
            elif raw[0xD01A] & 1:
                irq_pending = True               # the VIC holds the IRQ line
        if irq_pending and not (m.p & 0x04):
            irq_pending = False
            if raw[0xD01A] & 1:
                res.irqs += 1
                push(m.pc >> 8)
                push(m.pc)
                push(m.p & ~0x10)
                m.p |= 0x04
                push(m.a)
                push(m.x)
                push(m.y)
                m.pc = raw[0x314] | raw[0x315] << 8
                m.processorCycles += INTERRUPT_CYCLES
                if not in_irq:
                    before = raw[0xD018]
                    irq_at = m.processorCycles
                in_irq += 1
    return res


def decode_cycles(prg: bytes, frames: int, mainloop: int, ready: int, shown: int) -> list[int]:
    """CPU cycles the ACX player needs to decrunch each frame (no interrupts,
    no bad lines): the time from leaving the main loop's wait to coming back.
    mainloop / ready / shown: addresses from ACME's symbol list."""
    m = MPU()
    mem = m.memory
    load = prg[0] | prg[1] << 8
    mem[load:load + len(prg) - 2] = list(prg[2:])
    mem[KERNAL_IRQ_EXIT:KERNAL_IRQ_EXIT + 6] = [0x68, 0xA8, 0x68, 0xAA, 0x68, 0x40]
    m.pc = sys_address(prg)
    m.sp = 0xFF
    out = []
    last = None
    while len(out) < frames:
        m.step()
        if m.pc == mainloop and mem[ready]:
            if last is not None:
                out.append(m.processorCycles - last)
            mem[ready] = 0                      # the interrupt shows the frame
            mem[shown] ^= 1
            last = m.processorCycles
    return out
