import subprocess, struct, sys
from pathlib import Path
src = Path('gm3test.asm').read_text()
for mb in (2, 4, 16):
    banks = mb * 128
    s = (src.replace('@BANKSHI@', str(banks // 256)).replace('@MB@', str(mb))
           .replace('@MBTXT@', f'"{mb}"').replace('@BANKTXT@', f'"{banks}"'))
    Path('t.asm').write_text(s)
    subprocess.run(['acme', 't.asm'], check=True)
    b0 = bytearray(Path('gm3test.bin').read_bytes())
    b0 += bytes(0x2000 - len(b0))
    def scr(c):  # screen code of an upper case letter / digit (ACME !scr)
        return ord(c) - 64 if c.isalpha() else ord(c)
    out = bytearray(b'C64 CARTRIDGE   ')
    out += struct.pack('>IHHBB6x', 0x40, 0x0100, 62, 0, 1)   # GMod3, EXROM active, GAME off
    out += f'ANIM8OR GMOD3 TEST {mb} MB'.encode().ljust(32, b'\0')
    for bank in range(banks):
        lo, hi = bank & 255, bank >> 8
        if bank == 0:
            d = bytearray(b0)
        else:
            d = bytearray((i * 3 + bank) & 255 for i in range(0x2000))   # filler
        d[0x10:0x15] = bytes([7, 13, 0x33, lo, hi])                       # "GM3", bank
        t = (lo * 7 + hi * 29 + 1) & 255
        d[0x1f00:0x2000] = bytes((i + t) & 255 for i in range(256))
        out += b'CHIP' + struct.pack('>IHHHH', 0x2010, 2, bank, 0x8000, 0x2000) + d
    Path(f'anim8or_gmod3_test_{mb}mb.crt').write_bytes(out)
    print(mb, 'MB', len(out))
