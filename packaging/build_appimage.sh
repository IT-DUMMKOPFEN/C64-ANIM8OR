#!/bin/sh
# Build the Linux AppImage from the PyInstaller folder dist/C64-ANIM8OR.
#   sh packaging/build_appimage.sh 0.8a
set -eu
VERSION="${1:-0.8a}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APPDIR="$ROOT/build/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/lib"
cp -a "$ROOT/dist/C64-ANIM8OR" "$APPDIR/usr/lib/"
cp "$ROOT/packaging/appimage/AppRun" "$APPDIR/AppRun"
chmod +x "$APPDIR/AppRun"
cp "$ROOT/packaging/appimage/c64-anim8or.desktop" "$APPDIR/"
cp "$ROOT/packaging/icon_256.png" "$APPDIR/c64-anim8or.png"
mkdir -p "$APPDIR/usr/share/doc/c64-anim8or"
cp -R "$ROOT/LICENSE" "$ROOT/README.md" "$ROOT/licenses" "$APPDIR/usr/share/doc/c64-anim8or/"
TOOL="$ROOT/build/appimagetool-x86_64.AppImage"
if [ ! -x "$TOOL" ]; then
  curl -sSL -o "$TOOL" \
    https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
  chmod +x "$TOOL"
fi
mkdir -p "$ROOT/release"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$TOOL" --no-appstream "$APPDIR" \
  "$ROOT/release/C64-ANIM8OR-$VERSION-linux-x86_64.AppImage"
