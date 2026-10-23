**C64-ANIM8OR 0.8a – Experimental tool.** Idea and packer by IT-Dummkopfen.

Turns GIF animations and videos (MP4 …) into black-and-white PETSCII animations
that play on a real Commodore 64 – flicker-free and in an endless loop.

### Downloads

| System | File |
|---|---|
| Windows 10/11 (64 bit) | `C64-ANIM8OR-0.8a-windows-x64.zip` – unzip, start `C64-ANIM8OR.exe` |
| macOS 11+ (Apple Silicon) | `C64-ANIM8OR-0.8a-macos-arm64.dmg` – drag the app to *Applications* |
| Linux (x86-64) | `C64-ANIM8OR-0.8a-linux-x86_64.AppImage` – `chmod +x`, then start |
| Linux (x86-64) | `C64-ANIM8OR-0.8a-linux-x86_64.tar.gz` – the same without AppImage |

**macOS:** the app is not signed by Apple. On the first start, right-click the
app and choose *Open*, or allow it in *System Settings › Privacy & Security*.

**Windows:** SmartScreen may warn about an unknown publisher – choose
*More info › Run anyway*.

### What's in 0.8a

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
