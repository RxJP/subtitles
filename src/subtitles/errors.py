"""Exceptions raised by the subtitle pipeline."""


class SubtitleError(Exception):
    """Base class for expected, user-facing pipeline failures."""


class ValidationError(SubtitleError):
    """The user supplied invalid arguments or an unsupported language pair."""


class UnsupportedLanguageError(ValidationError):
    """The requested translation cannot be performed by Whisper."""


class MediaError(SubtitleError):
    """The input media could not be read or converted to audio."""


class CheckpointError(SubtitleError):
    """A saved checkpoint is unreadable or structurally invalid."""


class ModelLoadError(SubtitleError):
    """The Whisper model could not be loaded on the requested device."""


class TranscriptionError(SubtitleError):
    """Transcription failed; any completed segments remain checkpointed."""


class SpeechDetectionError(SubtitleError):
    """Voice activity detection failed before transcription could start."""
