"""Tests for language validation."""

from __future__ import annotations

import pytest

from subtitles.errors import UnsupportedLanguageError, ValidationError
from subtitles.languages import normalize_language, validate_language_pair


def test_normalize_language() -> None:
    assert normalize_language(" EN ") == "en"
    assert normalize_language("zh") == "zh"
    assert normalize_language("auto", allow_auto=True) is None
    assert normalize_language("", allow_auto=True) is None


def test_normalize_language_rejects_unknown_or_disallowed_auto() -> None:
    with pytest.raises(ValidationError):
        normalize_language("auto", allow_auto=False, name="output language")
    with pytest.raises(ValidationError):
        normalize_language("xx", name="input language")


@pytest.mark.parametrize(
    ("input_language", "output_language"),
    [
        ("en", "en"),
        ("es", "es"),
        (None, "es"),
        (None, "en"),
        ("es", "en"),
        ("ja", "en"),
    ],
)
def test_valid_language_pairs(input_language: str | None, output_language: str) -> None:
    validate_language_pair(input_language, output_language)


@pytest.mark.parametrize(("input_language", "output_language"), [("fr", "de"), ("en", "es")])
def test_non_english_translation_is_rejected(
    input_language: str | None, output_language: str
) -> None:
    with pytest.raises(UnsupportedLanguageError, match="only translate into English"):
        validate_language_pair(input_language, output_language)
