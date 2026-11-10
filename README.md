# C64-ANIM8OR

**Version 0.9a – Experimental tool.** Idea and packer by **IT-Dummkopfen**.

C64-ANIM8OR turns GIF animations and videos into black-and-white PETSCII
animations that play on a real Commodore 64 – flicker-free and in an endless
loop. Every C64 text character becomes one "pixel", so the picture is
40 × 25 cells – or, with the quality **quarter blocks**, every character shows
2 × 2 quarter blocks (16 PETSCII characters) and the picture has 80 × 50 points.

The data packer is an **in-house development**: a nibble-based run-length
format with frame-to-frame commands, designed for this tool and unpacked by the
C64 in real time. In addition there is the **ACX cruncher**, an LZ cruncher made
for video that uses the previous frame as its dictionary (also shifted, for
motion): the data is usually 35–65 % of the nibble packer's size, and it makes
**grey** and **16-colour** animations possible.

## Features

- Import **GIF** animations and **videos** (MP4, MOV, WEBM, MKV, AVI …)
- Every format is fitted to the C64 screen (4:3): the **centre 4:3 part** is used
- Colour → black/white: brightness, contrast, gamma, saturation, red/green/blue,
  invert, threshold by hand or **automatic**
- **Quality:** full blocks (40 × 25, data format v3) or quarter blocks
  (80 × 50, data format v4; sharper, about 2.5–4.5× the memory)
- **Packer:** the ANIM8OR nibble packer, the **ACX cruncher** (smallest),
  **TURBO** (fastest: 25 fps with sound on the EasyFlash), **DELTA** (fast,
  ~30 % smaller than TURBO) or **DELTA + Huffman** (nearly ACX size, faster)
- **Colours** (ACX cruncher): black/white, **grey** (black, 3 greys, white),
  **16 colours** – one colour per character cell, flicker-free via bitmap mode –
  or **16-colour PETSCII**: all 256 C64 characters × 16 colours per cell
- **Flicker filter**: a cell only changes if the new value lasts 2–4 frames
  (all packers; typically 10–45 % less data)
- **End of the film** (ACX cruncher): loop forever or ask *PLAY AGAIN? (Y/N)*
- **EasyFlash cartridge** (`.crt`, 1 MB for the animation): plays at power-on,
  with ACME source and data as separate files; nibble packer or ACX cruncher
- **PETSCII** in 16 colours, grey, one colour or **2 colours with shading**
  (classic PETSCII-art look, presets such as the C64 start screen)
- **Disk** (`.d64`, about 164 KB for the animation): one 1541 disk; the
  player sends a fast loader into the drive and streams the film while it
  plays (black/white full or quarter blocks, ACX, TURBO or DELTA, no sound;
  needs a real 1541 or VICE with true drive emulation)
- **Sound** on the cartridge: the video's sound as 4-bit samples (4, 6 or
  8 kHz) through the SID volume, played by an NMI straight from the cartridge –
  never stutters, in step with the picture
- **Speed check** (ACX): simulates the C64 and tells whether it keeps up
- **3–25 frames per second** (a warning appears from 12 fps, 10 fps with
  quarter blocks), start/end range
- **Side-by-side preview** of source and C64 result at the chosen frame rate
- **C64 memory** display at the bottom with a warning, and **Fit to memory**
- **Export**: the data (`NAME_data.asm`, ACME `!byte` lines), the fully
  commented player (`NAME_player.asm`) and a ready-to-run **`NAME.prg`**
  (black screen and border, endless loop)
- **Day mode** and a **C64-blue night mode**
- Complete **help page** (packer format, player script, step-by-step guide)

## Download

See [Releases](../../releases): Windows 10/11 (zip), macOS on Apple Silicon
(dmg) and Linux (AppImage and tar.gz).

- **macOS:** the app is not signed. Right-click it and choose *Open* the first
  time, or allow it in *System Settings › Privacy & Security*.
- **Linux:** `chmod +x C64-ANIM8OR-*.AppImage` and start it. If Qt complains
  about the "xcb" plugin, install `libxcb-cursor0`.

## Run from source

```sh
python -m pip install -r requirements.txt
python -m anim8or
```

Python 3.10 or newer.

## Using the result on the C64

- **VICE:** drag `NAME.prg` into the emulator window (PAL model). A `.d64`
  too (`LOAD"*",8,1`, `RUN`; true drive emulation on, drive type 1541).
- **Real C64:** copy `NAME.prg` to your floppy / SD2IEC / 1541 Ultimate and
  type `LOAD"NAME",8` and `RUN`.
- **Change the player:** edit `NAME_player.asm` and build it with
  [ACME](https://sourceforge.net/projects/acme-crossass/):
  `acme NAME_player.asm`.

## Project layout

| Path | Content |
|---|---|
| `anim8or/core/` | import, image processing, **packer**, decoder, PRG builder, export |
| `anim8or/ui/` | the Qt user interface, help and info pages |
| `anim8or/resources/player_template.asm` | the C64 player (ACME source, commented step by step) |
| `anim8or/resources/player_quarter_template.asm` | the C64 player for quarter blocks |
| `anim8or/core/cruncher.py` | the ACX cruncher and its reference decruncher |
| `anim8or/resources/player_acx_template.asm` | the C64 player for ACX data (all modes, .prg and EasyFlash, sound) |
| `anim8or/resources/easyflash_template.asm` | the EasyFlash cartridge: CRT header, start code, data banks |
| `anim8or/core/d64.py`, `disk.py`, `resources/fastload_*.asm` | the disk version: D64 writer, the 1541 fast loader |
| `anim8or/core/easyflash.py`, `audio.py` | cartridge stream and image, sound import and 4-bit samples |
| `anim8or/resources/player*.bin` | the players assembled once (`tools/build_player.py`) |
| `tests/` | unit tests, ACME comparison, 6502 emulator test, UI test |
| `packaging/` | PyInstaller description, icons, AppImage files |
| `.github/workflows/` | CI (tests) and builds for Windows, macOS and Linux |

## Development

```sh
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v       # ACME and py65 enable more tests
python tools/build_player.py                  # after changing a player template
```

Builds for all systems are made by GitHub Actions (*Actions › Build › Run
workflow*). Enter a `release_tag` such as `v0.9` to publish the builds as a
GitHub release; pushing a tag `v…` does the same.

## License

The source code is MIT licensed – see [LICENSE](LICENSE).
Copyright © 2026 IT-Dummkopfen.

The ready-made downloads contain third-party libraries. The FFmpeg build that
comes with PyAV links the GPL-licensed x264/x265 libraries, so the downloads as
a whole are distributed under the GNU GPL v3 (details in [LICENSE](LICENSE)).
