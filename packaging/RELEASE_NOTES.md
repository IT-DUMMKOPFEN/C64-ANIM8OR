**C64-ANIM8OR 0.9a – Experimental tool.** Idea and packer by IT-Dummkopfen.

Turns GIF animations and videos (MP4 …) into PETSCII animations (black/white, grey, 16 colours or full PETSCII)
that play on a real Commodore 64 – flicker-free and in an endless loop.

### Downloads

| System | File |
|---|---|
| Windows 10/11 (64 bit) | `C64-ANIM8OR-0.9a-windows-x64.zip` – unzip, start `C64-ANIM8OR.exe` |
| macOS 11+ (Apple Silicon) | `C64-ANIM8OR-0.9a-macos-arm64.dmg` – drag the app to *Applications* |
| Linux (x86-64) | `C64-ANIM8OR-0.9a-linux-x86_64.AppImage` – `chmod +x`, then start |
| Linux (x86-64) | `C64-ANIM8OR-0.9a-linux-x86_64.tar.gz` – the same without AppImage |

**macOS:** the app is not signed by Apple. On the first start, right-click the
app and choose *Open*, or allow it in *System Settings › Privacy & Security*.

**Windows:** SmartScreen may warn about an unknown publisher – choose
*More info › Run anyway*.

### New in 0.9a

- **ACX cruncher**: a real LZ cruncher made for video. It copies from the
  previous frame (also shifted, for motion), the data is usually 35–65 % of
  the nibble packer's size – about twice as long animations
- **Grey** (black, 3 greys, white) and **16 colours** with the ACX cruncher,
  flicker-free via the hires bitmap mode
- Optional question at the end of the film: **PLAY AGAIN? (Y/N)**
- The ACME player for ACX data is exported fully commented, like the others
- **EasyFlash cartridge** (.crt): 1 MB for the animation, starts at power-on
- **Sound** on the cartridge: 4-bit samples at 4, 6 or 8 kHz, in step with the
  picture; ACME source of the cartridge and the data as separate files.
  The sound is played by an NMI straight from its own cartridge banks, so it
  never stutters, even if a frame is too heavy for the C64
- **Better sound**: compression, noise reduction, treble, low cut, normalise,
  volume and silent pauses; plain rounding instead of noise shaping (4 dB
  less audible noise), silence without hiss; **preview** for 6581, 8580 and
  the source; the player detects the SID and uses the 8580 digi fix only on
  the 8580
- **Speed check** (ACX): the app simulates the C64 and says whether it keeps up
- **Nibble packer on the cartridge** too (black/white, full or quarter blocks)
- **PETSCII** with all 256 characters, "full PETSCII" (text preferred),
  text + reversed, or letters/digits/signs only (lower/upper case set); each
  in 16 colours, grey levels or one colour (text and background colour
  selectable, default green on black); ACX and TURBO
- **TURBO packer**: a fast byte format for high frame rates – the C64 only
  copies the cells that change. 25 fps with 8 kHz sound plays on time on the
  EasyFlash (ACX fell seconds behind); the data is 2–3× the ACX size
- **Two more packers**: DELTA (TURBO against the last frame, with runs:
  about 30 % smaller, still fast) and DELTA + Huffman (nibble code: about
  half of TURBO, nearly ACX size, decodes faster than ACX)
- **PETSCII character set selectable**: upper case + graphics or lower + upper
  case, with every character choice and colour scheme.
- **Quick image preview**: while the film does not play, image changes are
  calculated only for the frame on screen; "Apply to the whole film" (or
  Play) calculates the film.
- **PETSCII in 2 colours with shading**: the look of classic PETSCII art -
  one character colour on one background, grey areas drawn with characters of
  the right density (checkerboards, letters, signs). Colour presets (C64 start
  screen: light blue on blue, green on black, black on white) and a selectable
  border colour.
- **Picture and sound stay together** (EasyFlash): PETSCII lost raster ticks
  while writing the colours (160 ms and more behind the sound) - fixed; and if
  the C64 is too slow for the chosen frame rate with sound, the app lowers it
  for the whole film and says so.
- **Progress bar** with the time still to wait while the app calculates.
- **Too large**: the bar shows the limit and by how many bytes and per cent the
  film is too large, and what would fit.
- Fixed: DELTA and HUFF could stop with "StopIteration" (quarter blocks,
  PETSCII); the settings panel was cut off on the right.
- **Disk version (.d64)**: one 1541 disk with about 164 KB for the film. The
  player sends a fast loader into the drive and streams the data into a 45 KB
  ring buffer while the film plays (about 1.1–1.4 KB/s). Black/white full or
  quarter blocks with ACX, TURBO or DELTA, no sound; the speed check also
  simulates the loader. Needs a real 1541 (or VICE with true drive
  emulation), not an SD2IEC
- **Flicker filter** for every packer and colour mode: a cell only changes if
  the new value lasts 2–4 frames (typically 10–45 % less data)
- Late frames are now shown at once and the film catches up (real time)
- macOS build on the macos-15 runner (macos-14 was retired by GitHub)

### Everything in 0.9a

- Import of GIF animations and videos (MP4, MOV, WEBM, MKV, AVI …)
- Centre 4:3 crop for every other format (e.g. 16:9)
- Colour → black/white with brightness, contrast, gamma, saturation, RGB
  channels, invert, manual or automatic threshold
- Quality: full blocks (40 × 25) or quarter blocks (80 × 50 with 16 PETSCII
  quarter-block characters, data format v4, about 2.5–4.5× the memory)
- 3–25 frames per second (warning from 12 fps, 10 fps with quarter blocks),
  start/end range
- Side-by-side preview (source and C64 result) at the chosen frame rate
- C64 memory display with warning, *Fit to memory* (shorten or lower the fps)
- Export: data as ACME `!byte` source, the commented ACME player source and a
  ready-to-run `.prg` (black screen and border, endless loop)
- Day mode and C64-blue night mode, full help and info page

This is an experimental version – please report problems in the issues.
