"""Data structures shared by the pipeline, checkpoint store, and writers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CHECKPOINT_VERSION = 2


@dataclass(frozen=True)
class Segment:
    """A single timed subtitle fragment."""

    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        if not isinstance(data, dict):
            raise TypeError("segment must be an object")
        start = float(data["start"])
        end = float(data["end"])
        text = data["text"]
        if not isinstance(text, str):
            raise TypeError("segment text must be a string")
        if start < 0 or end < start:
            raise ValueError("segment has invalid timestamps")
        return cls(start=start, end=end, text=text)


@dataclass(frozen=True)
class SourceFingerprint:
    """Identity of the input media file, used to validate checkpoints."""

    path: str
    size: int
    mtime_ns: int

    @classmethod
    def from_path(cls, path: Path) -> SourceFingerprint:
        resolved = path.resolve()
        stat = resolved.stat()
        return cls(path=str(resolved), size=stat.st_size, mtime_ns=stat.st_mtime_ns)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "mtime_ns": self.mtime_ns}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceFingerprint:
        if not isinstance(data, dict):
            raise TypeError("source must be an object")
        return cls(path=str(data["path"]), size=int(data["size"]), mtime_ns=int(data["mtime_ns"]))


@dataclass(frozen=True)
class JobOptions:
    """Options that affect transcription output and therefore checkpoint validity."""

    model: str = "large-v3"
    input_language: str | None = None
    output_language: str = "en"
    beam_size: int = 5
    vad: bool = True
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 2000
    vad_speech_pad_ms: int = 400

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "input_language": self.input_language,
            "output_language": self.output_language,
            "beam_size": self.beam_size,
            "vad": self.vad,
            "vad_threshold": self.vad_threshold,
            "vad_min_silence_ms": self.vad_min_silence_ms,
            "vad_speech_pad_ms": self.vad_speech_pad_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobOptions:
        if not isinstance(data, dict):
            raise TypeError("options must be an object")
        input_language = data.get("input_language")
        if input_language is not None and not isinstance(input_language, str):
            raise TypeError("input_language must be a string or null")
        return cls(
            model=str(data["model"]),
            input_language=input_language,
            output_language=str(data["output_language"]),
            beam_size=int(data.get("beam_size", 5)),
            vad=bool(data.get("vad", True)),
            vad_threshold=float(data.get("vad_threshold", 0.5)),
            vad_min_silence_ms=int(data.get("vad_min_silence_ms", 2000)),
            vad_speech_pad_ms=int(data.get("vad_speech_pad_ms", 400)),
        )


@dataclass
class CheckpointState:
    """Everything needed to resume a job or write its final outputs."""

    source: SourceFingerprint
    options: JobOptions
    audio_duration: float
    language: str | None = None
    language_probability: float | None = None
    task: str | None = None
    segments: list[Segment] = field(default_factory=list)
    complete: bool = False
    version: int = CHECKPOINT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "source": self.source.to_dict(),
            "options": self.options.to_dict(),
            "audio_duration": round(self.audio_duration, 3),
            "language": self.language,
            "language_probability": (
                round(self.language_probability, 6)
                if self.language_probability is not None
                else None
            ),
            "task": self.task,
            "complete": self.complete,
            "segments": [segment.to_dict() for segment in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointState:
        if not isinstance(data, dict):
            raise TypeError("checkpoint must be an object")
        version = int(data.get("version", -1))
        if version != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint version {version}")
        language = data.get("language")
        if language is not None and not isinstance(language, str):
            raise TypeError("language must be a string or null")
        task = data.get("task")
        if task is not None and task not in {"transcribe", "translate"}:
            raise ValueError("task must be 'transcribe', 'translate', or null")
        probability = data.get("language_probability")
        raw_segments = data.get("segments", [])
        if not isinstance(raw_segments, list):
            raise TypeError("segments must be a list")
        duration = float(data["audio_duration"])
        if duration < 0:
            raise ValueError("audio_duration must not be negative")
        return cls(
            source=SourceFingerprint.from_dict(data["source"]),
            options=JobOptions.from_dict(data["options"]),
            audio_duration=duration,
            language=language,
            language_probability=float(probability) if probability is not None else None,
            task=task,
            segments=[Segment.from_dict(item) for item in raw_segments],
            complete=bool(data.get("complete", False)),
            version=version,
        )


@dataclass(frozen=True)
class PipelineConfig:
    """Resolved configuration for one subtitle job."""

    input_path: Path
    output_path: Path
    output_language: str
    input_language: str | None = None
    model: str = "large-v3"
    device: str = "cuda"
    compute_type: str | None = None
    beam_size: int = 5
    vad: bool = True
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 2000
    vad_speech_pad_ms: int = 400
    work_dir: Path | None = None
    transcript_path: Path | None = None
    fresh: bool = False
