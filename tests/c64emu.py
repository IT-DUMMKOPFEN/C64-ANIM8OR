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
