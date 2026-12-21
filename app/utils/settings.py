"""Persisted UI settings, tolerant of a corrupt or half-written file."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from ..config import DEPTH_DEFAULT_MM, SETTINGS_PATH, THEME_LIGHT

__all__ = ["Settings"]


@dataclass
class Settings:
    theme: str = THEME_LIGHT
    language: str = "tr"
    last_dir: str = ""
    depth_mm: float = DEPTH_DEFAULT_MM
    mode: str = "normal"
    extra_smooth: bool = False
    aprox: bool = False
    window_width: int = 1400
    window_height: int = 900

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = Path(path or SETTINGS_PATH)
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A broken settings file must never stop the app from starting.
            return cls()

        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, path: Path | None = None) -> None:
        path = Path(path or SETTINGS_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)          # atomic: no truncated file on a crash
