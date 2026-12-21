"""Translation coverage.

The failure this prevents is silent: a missing key renders as its identifier
(``kole.step2``) inside the UI, and nobody notices until a dentist screenshots
it. So the test parses the source for every ``t("...")`` call and asserts both
language files define it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.config import LANG_DIR
from app.utils import i18n

APP_DIR = Path(__file__).resolve().parent.parent / "app"

# t("key") and t('key'), including calls that pass keyword arguments.
CALL = re.compile(r"""\bt\(\s*['"]([^'"]+)['"]""")


def _keys_used_in_source() -> set[str]:
    used: set[str] = set()
    for path in APP_DIR.rglob("*.py"):
        used.update(CALL.findall(path.read_text(encoding="utf-8")))
    return used


def _load(lang: str) -> dict[str, str]:
    return json.loads((LANG_DIR / f"{lang}.json").read_text(encoding="utf-8"))


def test_source_actually_uses_translations():
    assert len(_keys_used_in_source()) > 40


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_every_used_key_exists(lang):
    strings = _load(lang)
    missing = sorted(_keys_used_in_source() - strings.keys())
    assert not missing, f"{lang}.json is missing: {missing}"


def test_language_files_have_identical_key_sets():
    tr, en = _load("tr"), _load("en")
    assert set(tr) == set(en), "a key added to one language must be added to both"


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_no_empty_strings(lang):
    empty = [k for k, v in _load(lang).items() if not v.strip()]
    assert not empty


def test_placeholders_match_across_languages():
    """A ``{value}`` in Turkish must also be in English, or formatting breaks."""
    tr, en = _load("tr"), _load("en")
    pattern = re.compile(r"\{[a-z_]+\}")
    for key in tr:
        assert set(pattern.findall(tr[key])) == set(pattern.findall(en[key])), key


def test_missing_key_is_visible_not_fatal():
    i18n.set_language("tr")
    assert i18n.t("no.such.key") == "no.such.key"


def test_falls_back_to_turkish_when_the_active_language_lacks_a_key(monkeypatch):
    monkeypatch.setattr(i18n, "_strings", {})
    assert i18n.t("tab.kole") == _load("tr")["tab.kole"]


def test_extra_placeholder_does_not_raise():
    i18n.set_language("tr")
    assert i18n.t("status.ready", unused="x") == _load("tr")["status.ready"]


def test_formatting_fills_placeholders():
    i18n.set_language("en")
    assert i18n.t("kole.depth", value="0.3") == "Depth: 0.3 mm"
