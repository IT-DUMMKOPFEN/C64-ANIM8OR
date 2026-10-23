# PyInstaller build description for C64-ANIM8OR
#   pyinstaller packaging/c64-anim8or.spec --noconfirm
# Produces dist/C64-ANIM8OR/ (Windows, Linux) or dist/C64-ANIM8OR.app (macOS).

import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(ROOT))
from anim8or import APP_NAME, VERSION  # noqa: E402

is_mac = sys.platform == "darwin"
is_win = sys.platform.startswith("win")

a = Analysis(
    [str(ROOT / "anim8or" / "__main__.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "anim8or" / "resources"), "anim8or/resources"),
           (str(ROOT / "licenses"), "licenses"),
           (str(ROOT / "LICENSE"), ".")],
    hiddenimports=["av", "av.video", "av.container"],
    excludes=["tkinter", "PySide6.QtNetwork", "PySide6.QtQml",
              "PySide6.QtQuick", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtXml"],
    noarchive=False,
)
# Linux: leave out the GTK platform theme of Qt and the GTK libraries it pulls in.
# They are not needed (the app uses the Fusion style) and bundled GTK libraries
# can clash with the GTK of the user's system.
GTK_PARTS = ("libqgtk3", "libgtk-3", "libgdk-3", "libgdk_pixbuf", "libatk-1", "libatk-bridge",
             "libatspi", "libpango", "libcairo", "libepoxy")
if sys.platform.startswith("linux"):
    a.binaries = [b for b in a.binaries
                  if not any(Path(b[0]).name.startswith(p) for p in GTK_PARTS)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    console=False,
    icon=str(ROOT / "packaging" / ("icon.icns" if is_mac else "icon.ico")),
    target_arch=None,
)

coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=APP_NAME)

if is_mac:
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=str(ROOT / "packaging" / "icon.icns"),
        bundle_identifier="de.it-dummkopfen.c64-anim8or",
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            "NSHumanReadableCopyright": "Copyright 2026 IT-Dummkopfen, MIT License",
        },
    )
