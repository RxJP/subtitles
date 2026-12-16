"""Language validation for Whisper."""

from __future__ import annotations

from .errors import UnsupportedLanguageError, ValidationError

# Language codes understood by Whisper large-v3 (mirrors faster-whisper's tokenizer).
SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "af",
    "am",
    "ar",
    "as",
    "az",
    "ba",
    "be",
    "bg",
    "bn",
    "bo",
    "br",
    "bs",
    "ca",
    "cs",
    "cy",
    "da",
    "de",
    "el",
    "en",
    "es",
    "et",
    "eu",
    "fa",
    "fi",
    "fo",
    "fr",
    "gl",
    "gu",
    "ha",
    "haw",
    "he",
    "hi",
    "hr",
    "ht",
    "hu",
    "hy",
    "id",
    "is",
    "it",
    "ja",
    "jw",
    "ka",
    "kk",
    "km",
    "kn",
    "ko",
    "la",
    "lb",
    "ln",
    "lo",
    "lt",
    "lv",
    "mg",
    "mi",
    "mk",
    "ml",
    "mn",
    "mr",
    "ms",
    "mt",
    "my",
    "ne",
    "nl",
    "nn",
    "no",
    "oc",
    "pa",
    "pl",
    "ps",
    "pt",
    "ro",
    "ru",
    "sa",
    "sd",
    "si",
    "sk",
    "sl",
    "sn",
    "so",
    "sq",
    "sr",
    "su",
    "sv",
    "sw",
    "ta",
    "te",
    "tg",
    "th",
    "tk",
    "tl",
    "tr",
    "tt",
    "uk",
    "ur",
    "uz",
    "vi",
    "yi",
    "yo",
    "zh",
    "yue",
)

_SUPPORTED_SET = frozenset(SUPPORTED_LANGUAGES)

_EXAMPLES = "en, es, fr, de, it, pt, ja, ko, zh"


def normalize_language(
    value: str, *, allow_auto: bool = False, name: str = "language"
) -> str | None:
    """Validate and normalize a language code.

    Returns ``None`` only when ``allow_auto`` is true and the value is ``auto``
    (or an empty string).
    """
    normalized = value.strip().lower().replace("_", "-")
    if allow_auto and normalized in {"", "auto"}:
        return None
    if normalized not in _SUPPORTED_SET:
        raise ValidationError(
            f"Unsupported {name} '{value}'. Use a Whisper ISO language code "
            f"(for example: {_EXAMPLES})."
        )
    return normalized


def validate_language_pair(input_language: str | None, output_language: str) -> None:
    """Reject language pairs that Whisper cannot handle before doing any work.

    faster-whisper transcribes in the spoken language and can only translate
    *into English*. An omitted input language is allowed for non-English
    outputs; the detected language is checked against the target after audio
    language detection.
    """
    if output_language == "en":
        return
    if input_language is None:
        return
    if input_language == output_language:
        return
    raise UnsupportedLanguageError(
        "Whisper can only translate into English; it cannot translate "
        f"'{input_language}' into '{output_language}'. Use --output-language en "
        "for translation, or choose the same language as the input for transcription."
    )
