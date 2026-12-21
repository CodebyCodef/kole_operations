"""Application-wide constants, paths and defaults."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "OtoKole Local"
APP_VERSION = "1.0.0"

# Must be set before pyvistaqt/qtpy is imported anywhere in the process.
os.environ.setdefault("QT_API", "pyside6")

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

LANG_DIR = APP_DIR / "lang"
ASSETS_DIR = APP_DIR / "assets"
QSS_PATH = APP_DIR / "ui" / "styles.qss"

USER_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "OtoKoleLocal"
USER_DIR.mkdir(parents=True, exist_ok=True)

SETTINGS_PATH = USER_DIR / "OtoKole_ayarlar.json"
LOG_PATH = USER_DIR / "OtoKole_log.txt"

MESH_FILTER = "Mesh (*.stl *.STL *.ply *.PLY *.obj *.OBJ *.dcm *.DCM)"

# Guard rails. A scanned arch is 200k-800k faces; 20M is already hostile.
MAX_FACES = 20_000_000
MAX_FILE_BYTES = 512 * 1024 * 1024

DEPTH_MIN_MM = 0.1
DEPTH_MAX_MM = 0.7
DEPTH_DEFAULT_MM = 0.3
DEPTH_STEP_MM = 0.1
# 0.8 and 1.0 exist in the product but are flagged as risky.
DEPTH_RISKY_MM = (0.8, 1.0)

THEME_LIGHT = "light"
THEME_DARK = "dark"

LANGUAGES = {
    "tr": "Türkçe",
    "en": "English",
}
