"""A minimal C64 for the tests: a 6502 (py65) plus a simulated raster interrupt.

Loads a .prg, starts it with SYS 2061 and triggers the IRQ once per PAL video
frame (19656 cycles). Records which screen is visible after every interrupt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from py65.devices.mpu6502 import MPU

CYCLES_PER_FRAME = 19656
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
    m.pc = 0x080D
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
D018_SCREENS = {0x14: 0x0400, 0x34: 0x0C00, 0x08: 0xC000, 0x18: 0xC400}


@dataclass
class AcxRun:
    irqs: int = 0
    switches: list = field(default_factory=list)      # IRQ number of every screen switch
    shown: list = field(default_factory=list)         # visible screen after every switch
    visible_changed_midframe: int = 0
    question_at: int = -1                             # cycle when the question appeared
    question_text: bytes = b""
    restarted: bool = False
    reset: bool = False
    d011: int = 0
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
    m.pc = 0x080D
    m.sp = 0xFF
    raw = mem._subject                              # direct access, no callbacks

    def visible():
        base = D018_SCREENS.get(raw[0xD018])
        return bytes(raw[base:base + 1000]) if base is not None else b""

    def push(v):
        raw[0x100 + m.sp] = v & 0xFF
        m.sp = (m.sp - 1) & 0xFF

    res = AcxRun()
    next_irq = CYCLES_PER_FRAME
    check_at = next_irq - CYCLES_PER_FRAME // 2
    last_visible = None
    q_addr = 0x0400 + 12 * 40 + 11
    while res.irqs < irqs:
        m.step()
        if m.pc == 0xFC00:
            res.reset = True
            break
        if m.pc == 0x080D and res.question_at >= 0:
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
            before = raw[0xD018]
            while m.pc != KERNAL_IRQ_EXIT:
                m.step()
            last_visible = visible()
            if raw[0xD018] != before:
                res.switches.append(res.irqs)
                res.shown.append(last_visible)
    res.d011 = raw[0xD011]
    res.dd00 = raw[0xDD00]
    return res
