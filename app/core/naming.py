"""Output naming, recovered from the shipped build's file dialog.

Rule: ``<original base>_<aprox><format><depth><_extra>.stl``

    restorasyon_ust_ince0.5.stl
    ust_aproxnormal0.5.stl
    ust_normal0.3_ekstra.stl

The product localises the format word (İnce/Normal vs fine/normal) and the
extra-smooth suffix (_ekstra / _extra), while ``aprox`` stays the same in both
languages.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["output_name", "split_names", "FORMAT_WORDS", "PART_NAMES"]

FORMAT_WORDS: dict[str, dict[str, str]] = {
    "tr": {"thin": "ince", "normal": "normal", "extra": "_ekstra"},
    "en": {"thin": "fine", "normal": "normal", "extra": "_extra"},
}

# Fixed names, not derived from the input. APP_SPEC.md §8 documents the product
# writing exactly these two files into the chosen folder, so a clinic's existing
# scripts keep finding them. The consequence is that splitting twice into the
# same folder overwrites the earlier parts -- same as the original.
PART_NAMES = ("PARÇA 1.stl", "PARÇA 2.stl")


def split_names() -> tuple[str, str]:
    """The two file names İş Ayır writes, in part order."""
    return PART_NAMES


def output_name(original: str | Path, mode: str, depth_mm: float, *,
                aprox: bool = False, extra_smooth: bool = False,
                lang: str = "tr", extension: str = ".stl") -> str:
    """Build the save name. ``mode`` is ``"thin"`` or ``"normal"``."""
    if mode not in ("thin", "normal"):
        raise ValueError(f"unknown mode: {mode!r}")

    words = FORMAT_WORDS.get(lang, FORMAT_WORDS["tr"])
    base = Path(original).stem

    tag = f"{words[mode]}{depth_mm:.1f}"
    if aprox:
        tag = "aprox" + tag
    if extra_smooth:
        tag += words["extra"]

    return f"{base}_{tag}{extension}"
