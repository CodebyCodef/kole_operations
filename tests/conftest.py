"""Pytest configuration.

Qt must be told which binding and which platform to use *before* ``qtpy`` (and
through it ``pyvistaqt``) is imported. Setting it here, in the first module
pytest loads, is what keeps the UI smoke test from opening a real window on a
build agent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
