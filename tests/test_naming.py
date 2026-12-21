"""Output file naming, recovered from the shipped build's save dialog.

The exact spelling is a compatibility surface: clinics and labs match files by
name, so ``ust_normal0.3_ekstra.stl`` has to stay byte-identical.
"""

from __future__ import annotations

import pytest

from app.core.naming import FORMAT_WORDS, output_name, split_names


@pytest.mark.parametrize("mode,depth,expected", [
    ("normal", 0.3, "ust_normal0.3.stl"),
    ("thin", 0.5, "ust_ince0.5.stl"),
])
def test_turkish_names(mode, depth, expected):
    assert output_name("ust.stl", mode, depth, lang="tr") == expected


@pytest.mark.parametrize("mode,depth,expected", [
    ("normal", 0.3, "ust_normal0.3.stl"),
    ("thin", 0.5, "ust_fine0.5.stl"),
])
def test_english_names(mode, depth, expected):
    assert output_name("ust.stl", mode, depth, lang="en") == expected


def test_aprox_prefix_comes_before_the_format_word():
    assert output_name("ust.stl", "normal", 0.5, aprox=True) == "ust_aproxnormal0.5.stl"


def test_extra_smooth_suffix():
    assert output_name("ust.stl", "normal", 0.3, extra_smooth=True) == \
        "ust_normal0.3_ekstra.stl"
    assert output_name("ust.stl", "normal", 0.3, extra_smooth=True, lang="en") == \
        "ust_normal0.3_extra.stl"


def test_aprox_and_extra_combine():
    assert output_name("ust.stl", "thin", 0.5, aprox=True, extra_smooth=True) == \
        "ust_aproxince0.5_ekstra.stl"


def test_depth_is_always_one_decimal():
    assert output_name("ust.stl", "normal", 0.25) == "ust_normal0.2.stl"


def test_extension_is_configurable():
    assert output_name("ust.stl", "normal", 0.3, extension=".ply") == "ust_normal0.3.ply"


def test_full_paths_are_reduced_to_their_stem():
    assert output_name(r"C:\cases\usta\tarama 01.stl", "normal", 0.3) == \
        "tarama 01_normal0.3.stl"


def test_unknown_mode_is_a_programming_error():
    with pytest.raises(ValueError, match="unknown mode"):
        output_name("ust.stl", "medium", 0.3)


def test_unknown_language_falls_back_to_turkish():
    assert output_name("ust.stl", "thin", 0.4, lang="de") == "ust_ince0.4.stl"


def test_both_languages_define_the_same_words():
    assert set(FORMAT_WORDS["tr"]) == set(FORMAT_WORDS["en"]) == {"thin", "normal", "extra"}


def test_split_part_names_are_fixed_and_ordered():
    """The product writes exactly these two names (APP_SPEC.md §8)."""
    assert split_names() == ("PARÇA 1.stl", "PARÇA 2.stl")
