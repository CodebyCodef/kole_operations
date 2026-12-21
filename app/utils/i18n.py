"""Translations.

A dict of JSON files, not Qt ``.ts``: five languages of ~80 short strings each
is not worth the toolchain, and a JSON file can be edited by whoever runs the
clinic without a build step.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import LANG_DIR

__all__ = ["set_language", "current_language", "t"]

_current = "tr"
_strings: dict[str, str] = {}
_cache: dict[str, dict[str, str]] = {}


def _load(lang: str) -> dict[str, str]:
    if lang in _cache:
        return _cache[lang]
    path = LANG_DIR / f"{lang}.json"
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    _cache[lang] = data
    return data


def set_language(lang: str) -> None:
    global _current, _strings
    _current = lang
    _strings = _load(lang)


def current_language() -> str:
    return _current


def t(key: str, **kwargs) -> str:
    """Translate ``key``; fall back to Turkish, then to the key itself.

    A missing key is visible rather than fatal -- the UI keeps working, the
    label just shows its identifier.
    """
    text = _strings.get(key) or _load("tr").get(key) or key
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError):
            return text
    return text


set_language(_current)
