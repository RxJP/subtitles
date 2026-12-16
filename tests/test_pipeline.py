"""Pipeline tests using a fake model and fake audio extractor (no GPU needed)."""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subtitles.checkpoint import (
    AUDIO_FILENAME,
    CHECKPOINT_FILENAME,
    load_checkpoint,
    save_checkpoint,
)
from subtitles.errors import (
    SubtitleError,
    TranscriptionError,
    UnsupportedLanguageError,
    ValidationError,
)
from subtitles.pause import NeverPause
from subtitles.pipeline import PipelineConfig, run_pipeline
from subtitles.schema import CheckpointState, JobOptions, Segment, SourceFingerprint


@dataclass
class FakeSegment:
    start: float
    end: float
    text: str


class ManualPause:
    def __init__(self, requested: bool = False) -> None:
        self._requested = requested

    @property
    def requested(self) -> bool:
        return self._requested

    def request_pause(self) -> None:
        self._requested = True


class FakeModel:
    """Mimics the parts of faster_whisper.WhisperModel used by the pipeline."""

    def __init__(
        self,
        segments: list[FakeSegment],
        *,
        language: str = "en",
        probability: float = 0.98,
        pause: ManualPause | None = None,
        pause_after_yield: int | None = None,
        error_after_yield: int | None = None,
    ) -> None:
        self.segments = segments
        self.language = language
        self.probability = probability
        self.pause = pause
        self.pause_after_yield = pause_after_yield
        self.error_after_yield = error_after_yield
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio: str, **kwargs: Any):
        self.calls.append({"audio": audio, **kwargs})
        detected = kwargs.get("language") or self.language
        clip_start = 0.0
        clip = kwargs.get("clip_timestamps")
        if clip:
            clip_start = float(clip[0])
        remaining = [seg for seg in self.segments if seg.start >= clip_start - 1e-6]
        info = SimpleNamespace(language=detected, language_probability=self.probability)

        def generator():
            for index, seg in enumerate(remaining):
                yield SimpleNamespace(start=seg.start, end=seg.end, text=seg.text)
                if self.pause_after_yield == index and self.pause is not None:
                    self.pause.request_pause()
                if self.error_after_yield == index:
                    raise RuntimeError("simulated decoder failure")

        return generator(), info


class FakeFactory:
    def __init__(self, *models: Any) -> None:
        self._models = list(models)
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, model_name: str, device: str, compute_type: str) -> Any:
        self.calls.append((model_name, device, compute_type))
        if not self._models:
            raise AssertionError("model factory called more times than expected")
        model = self._models.pop(0)
        if isinstance(model, BaseException):
            raise model
        return model


class FakeExtractor:
    def __init__(self, duration: float = 10.0) -> None:
        self.duration = duration
        self.calls: list[tuple[Path, Path]] = []

    def __call__(self, input_path: Path, wav_path: Path) -> None:
        self.calls.append((input_path, wav_path))
        write_silence(wav_path, self.duration)


class UnusedFactory:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *args: Any) -> Any:
        self.calls += 1
        raise AssertionError("model should not have been loaded")


def write_silence(path: Path, duration: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * int(16000 * duration))


SEGMENTS = [
    FakeSegment(0.0, 2.5, "Hola"),
    FakeSegment(2.5, 5.0, "como estas"),
    FakeSegment(5.0, 8.25, "bien gracias"),
    FakeSegment(8.25, 10.0, "hasta luego"),
]


@pytest.fixture
def media(tmp_path: Path) -> SimpleNamespace:
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"fake video bytes")
    output_path = tmp_path / "out" / "movie.srt"
    return SimpleNamespace(input=input_path, output=output_path)


def make_config(media: SimpleNamespace, **overrides: Any) -> PipelineConfig:
    values: dict[str, Any] = {
        "input_path": media.input,
        "output_path": media.output,
        "output_language": "en",
        "input_language": None,
        "model": "large-v3",
        "device": "cuda",
        "compute_type": None,
        "beam_size": 5,
    }
    values.update(overrides)
    return PipelineConfig(**values)


def first_call(model: FakeModel) -> dict[str, Any]:
    assert len(model.calls) == 1
    return model.calls[0]


def test_full_run_writes_outputs_and_cleans_up(media: SimpleNamespace) -> None:
    model = FakeModel(SEGMENTS, language="es", probability=0.975)
    factory = FakeFactory(model)
    extractor = FakeExtractor(duration=10.0)
    logs: list[str] = []

    result = run_pipeline(
        make_config(media),
        pause=NeverPause(),
        log=logs.append,
        model_factory=factory,
        audio_extractor=extractor,
    )

    assert result.completed is True
    assert result.paused is False
    assert result.resumed is False
    assert result.output_path == media.output.resolve()
    assert result.transcript_path == media.output.with_suffix(".transcript.json").resolve()
    assert factory.calls == [("large-v3", "cuda", "float16")]
    assert len(extractor.calls) == 1

    call = first_call(model)
    assert call["audio"].endswith(AUDIO_FILENAME)
    assert call["language"] is None
    assert call["task"] == "translate"
    assert call["beam_size"] == 5
    assert "clip_timestamps" not in call

    assert media.output.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:02,500\nHola\n\n"
        "2\n00:00:02,500 --> 00:00:05,000\ncomo estas\n\n"
        "3\n00:00:05,000 --> 00:00:08,250\nbien gracias\n\n"
        "4\n00:00:08,250 --> 00:00:10,000\nhasta luego\n"
    )
    transcript = json.loads(
        media.output.with_suffix(".transcript.json").read_text(encoding="utf-8")
    )
    assert transcript["source_language"] == "es"
    assert transcript["source_language_probability"] == 0.975
    assert transcript["output_language"] == "en"
    assert transcript["task"] == "translate"
    assert transcript["model"] == "large-v3"
    assert [seg["text"] for seg in transcript["segments"]] == [s.text for s in SEGMENTS]
    assert [seg["id"] for seg in transcript["segments"]] == [1, 2, 3, 4]

    assert not result.work_dir.exists()
    assert any("detected" in line for line in logs)
    assert any("Finished: 4 subtitle segment(s)." in line for line in logs)


def test_transcription_in_same_language(media: SimpleNamespace) -> None:
    model = FakeModel(SEGMENTS, language="es")
    result = run_pipeline(
        make_config(media, input_language="ES", output_language="es"),
        model_factory=FakeFactory(model),
        audio_extractor=FakeExtractor(),
    )
    call = first_call(model)
    assert call["language"] == "es"
    assert call["task"] == "transcribe"
    transcript = json.loads(result.transcript_path.read_text(encoding="utf-8"))
    assert transcript["source_language"] == "es"
    assert transcript["task"] == "transcribe"


def test_compute_type_and_custom_outputs(media: SimpleNamespace, tmp_path: Path) -> None:
    model = FakeModel(SEGMENTS, language="en")
    transcript_path = tmp_path / "custom" / "transcript.json"
    work_dir = tmp_path / "custom-work"
    factory = FakeFactory(model)
    result = run_pipeline(
        make_config(
            media,
            input_language="en",
            device="cpu",
            compute_type="int8",
            beam_size=2,
            transcript_path=transcript_path,
            work_dir=work_dir,
        ),
        model_factory=factory,
        audio_extractor=FakeExtractor(),
    )
    assert factory.calls == [("large-v3", "cpu", "int8")]
    call = first_call(model)
    assert call["task"] == "transcribe"
    assert call["beam_size"] == 2
    assert result.transcript_path == transcript_path.resolve()
    assert transcript_path.exists()
    assert not work_dir.exists()


def test_default_compute_type_for_cpu_and_auto(media: SimpleNamespace) -> None:
    model = FakeModel(SEGMENTS, language="en")
    factory = FakeFactory(model)
    run_pipeline(
        make_config(media, input_language="en", device="cpu"),
        model_factory=factory,
        audio_extractor=FakeExtractor(),
    )
    assert factory.calls == [("large-v3", "cpu", "int8")]


def test_auto_input_with_non_english_target_requires_matching_detected_language(
    media: SimpleNamespace,
) -> None:
    model = FakeModel(SEGMENTS, language="fr")
    factory = FakeFactory(model)
    extractor = FakeExtractor()
    config = make_config(media, input_language=None, output_language="es")

    with pytest.raises(UnsupportedLanguageError, match="detected as 'fr'"):
        run_pipeline(config, model_factory=factory, audio_extractor=extractor)

    assert not media.output.exists()
    assert media.output.with_suffix(".transcript.json").exists() is False
    # The unusable job's work directory is cleaned up.
    assert not (media.output.parent / f"{media.output.name}.work").exists()

    # The same detected language is accepted when the target matches it.
    result = run_pipeline(
        make_config(media, input_language=None, output_language="fr"),
        model_factory=FakeFactory(FakeModel(SEGMENTS, language="fr")),
        audio_extractor=extractor,
    )
    assert result.completed
    assert result.resumed is False
    assert len(extractor.calls) == 2  # options changed, so the job restarted


def test_pause_and_resume_continues_after_last_saved_segment(media: SimpleNamespace) -> None:
    pause = ManualPause()
    first_model = FakeModel(
        SEGMENTS,
        language="es",
        probability=0.97,
        pause=pause,
        pause_after_yield=1,
    )
    logs: list[str] = []
    first = run_pipeline(
        make_config(media),
        pause=pause,
        log=logs.append,
        model_factory=FakeFactory(first_model),
        audio_extractor=FakeExtractor(),
    )

    assert first.paused is True
    assert first.completed is False
    assert first.resumed is False
    assert [seg.text for seg in first.state.segments] == ["Hola", "como estas"]
    assert not media.output.exists()

    work_dir = first.work_dir
    assert (work_dir / AUDIO_FILENAME).exists()
    saved = load_checkpoint(work_dir)
    assert saved is not None
    assert saved.complete is False
    assert saved.language == "es"
    assert saved.language_probability == 0.97
    assert saved.task == "translate"
    assert [seg.text for seg in saved.segments] == ["Hola", "como estas"]

    second_model = FakeModel(SEGMENTS, language="es")
    extractor = FakeExtractor()
    second = run_pipeline(
        make_config(media),
        pause=NeverPause(),
        log=logs.append,
        model_factory=FakeFactory(second_model),
        audio_extractor=extractor,
    )

    assert second.completed is True
    assert second.paused is False
    assert second.resumed is True
    assert extractor.calls == []  # cached audio was reused
    assert any("Resuming from checkpoint: 2 segment(s)" in line for line in logs)

    call = first_call(second_model)
    # Detected language is persisted, so it is passed explicitly on resume.
    assert call["language"] == "es"
    assert call["task"] == "translate"
    assert call["clip_timestamps"] == [5.0, 10.0]

    assert [seg.text for seg in second.state.segments] == [s.text for s in SEGMENTS]
    srt = media.output.read_text(encoding="utf-8")
    for text in ("Hola", "como estas", "bien gracias", "hasta luego"):
        assert srt.count(text) == 1
    transcript = json.loads(second.transcript_path.read_text(encoding="utf-8"))
    assert len(transcript["segments"]) == 4
    assert not work_dir.exists()


def test_pause_before_first_segment_does_not_load_model(media: SimpleNamespace) -> None:
    pause = ManualPause(requested=True)
    first = run_pipeline(
        make_config(media),
        pause=pause,
        model_factory=UnusedFactory(),
        audio_extractor=FakeExtractor(),
    )
    assert first.paused is True
    assert first.state.segments == []
    assert first.resumed is False
    assert (first.work_dir / AUDIO_FILENAME).exists()
    assert (first.work_dir / CHECKPOINT_FILENAME).exists()
    assert not media.output.exists()

    model = FakeModel([FakeSegment(0.0, 1.0, "one"), FakeSegment(1.0, 2.0, "two")], language="en")
    extractor = FakeExtractor()
    second = run_pipeline(
        make_config(media, input_language="en"),
        pause=NeverPause(),
        model_factory=FakeFactory(model),
        audio_extractor=extractor,
    )
    # Input language changed from auto to explicit 'en', so this is a new job.
    assert second.resumed is False
    assert len(extractor.calls) == 1
    assert [seg.text for seg in second.state.segments] == ["one", "two"]


def test_pause_before_first_segment_same_options_resumes_audio(media: SimpleNamespace) -> None:
    pause = ManualPause(requested=True)
    run_pipeline(
        make_config(media),
        pause=pause,
        model_factory=UnusedFactory(),
        audio_extractor=FakeExtractor(),
    )

    model = FakeModel(SEGMENTS, language="es")
    extractor = FakeExtractor()
    second = run_pipeline(
        make_config(media),
        pause=NeverPause(),
        model_factory=FakeFactory(model),
        audio_extractor=extractor,
    )

    assert second.completed is True
    assert second.resumed is True
    assert extractor.calls == []
    assert "clip_timestamps" not in first_call(model)  # nothing saved yet -> start at 0
    assert [seg.text for seg in second.state.segments] == [s.text for s in SEGMENTS]


def test_resume_reextracts_missing_audio(media: SimpleNamespace) -> None:
    pause = ManualPause()
    first_model = FakeModel(SEGMENTS, pause=pause, pause_after_yield=1, language="es")
    first = run_pipeline(
        make_config(media),
        pause=pause,
        model_factory=FakeFactory(first_model),
        audio_extractor=FakeExtractor(),
    )
    (first.work_dir / AUDIO_FILENAME).unlink()

    second_model = FakeModel(SEGMENTS, language="es")
    extractor = FakeExtractor()
    second = run_pipeline(
        make_config(media),
        pause=NeverPause(),
        model_factory=FakeFactory(second_model),
        audio_extractor=extractor,
    )
    assert len(extractor.calls) == 1
    assert second.completed
    assert second.resumed
    assert first_call(second_model)["clip_timestamps"] == [5.0, 10.0]
    assert [seg.text for seg in second.state.segments] == [s.text for s in SEGMENTS]


def test_fresh_restarts_paused_job(media: SimpleNamespace) -> None:
    pause = ManualPause()
    first_model = FakeModel(SEGMENTS, pause=pause, pause_after_yield=1, language="es")
    run_pipeline(
        make_config(media),
        pause=pause,
        model_factory=FakeFactory(first_model),
        audio_extractor=FakeExtractor(),
    )

    fresh_model = FakeModel(SEGMENTS, language="es")
    extractor = FakeExtractor()
    result = run_pipeline(
        make_config(media, fresh=True),
        pause=NeverPause(),
        model_factory=FakeFactory(fresh_model),
        audio_extractor=extractor,
    )
    assert result.completed
    assert result.resumed is False
    assert len(extractor.calls) == 1
    assert "clip_timestamps" not in first_call(fresh_model)
    assert [seg.text for seg in result.state.segments] == [s.text for s in SEGMENTS]


def test_changed_input_invalidates_checkpoint(media: SimpleNamespace) -> None:
    pause = ManualPause(requested=True)
    run_pipeline(
        make_config(media),
        pause=pause,
        model_factory=UnusedFactory(),
        audio_extractor=FakeExtractor(),
    )

    media.input.write_bytes(b"different video bytes with new length")
    model = FakeModel(SEGMENTS, language="es")
    extractor = FakeExtractor()
    logs: list[str] = []
    result = run_pipeline(
        make_config(media),
        pause=NeverPause(),
        log=logs.append,
        model_factory=FakeFactory(model),
        audio_extractor=extractor,
    )
    assert result.completed
    assert result.resumed is False
    assert len(extractor.calls) == 1
    assert "clip_timestamps" not in first_call(model)
    assert any("input file" in line and "Starting a new job" in line for line in logs)


def test_changed_options_invalidate_checkpoint(media: SimpleNamespace) -> None:
    pause = ManualPause(requested=True)
    run_pipeline(
        make_config(media, input_language="es", output_language="en"),
        pause=pause,
        model_factory=UnusedFactory(),
        audio_extractor=FakeExtractor(),
    )

    model = FakeModel(SEGMENTS, language="es")
    extractor = FakeExtractor()
    logs: list[str] = []
    result = run_pipeline(
        make_config(media, input_language="es", output_language="es"),
        pause=NeverPause(),
        log=logs.append,
        model_factory=FakeFactory(model),
        audio_extractor=extractor,
    )
    assert result.completed
    assert result.resumed is False
    assert len(extractor.calls) == 1
    assert first_call(model)["task"] == "transcribe"
    assert any("options changed" in line for line in logs)


def test_corrupt_checkpoint_is_replaced(media: SimpleNamespace) -> None:
    work_dir = media.output.parent / f"{media.output.name}.work"
    work_dir.mkdir(parents=True)
    (work_dir / CHECKPOINT_FILENAME).write_text("{broken", encoding="utf-8")

    model = FakeModel(SEGMENTS, language="es")
    logs: list[str] = []
    result = run_pipeline(
        make_config(media),
        log=logs.append,
        model_factory=FakeFactory(model),
        audio_extractor=FakeExtractor(),
    )
    assert result.completed
    assert any("Warning:" in line and "Starting a new job" in line for line in logs)
    assert len(result.state.segments) == 4


def test_transcription_error_keeps_checkpoint_and_resume_completes(
    media: SimpleNamespace,
) -> None:
    broken_model = FakeModel(SEGMENTS, language="es", error_after_yield=0)
    with pytest.raises(TranscriptionError, match="after 1 saved segment"):
        run_pipeline(
            make_config(media),
            model_factory=FakeFactory(broken_model),
            audio_extractor=FakeExtractor(),
        )

    checkpoint = load_checkpoint(media.output.parent / f"{media.output.name}.work")
    assert checkpoint is not None
    assert [seg.text for seg in checkpoint.segments] == ["Hola"]
    assert not media.output.exists()

    resumed_model = FakeModel(SEGMENTS, language="es")
    extractor = FakeExtractor()
    result = run_pipeline(
        make_config(media),
        model_factory=FakeFactory(resumed_model),
        audio_extractor=extractor,
    )
    assert result.completed
    assert result.resumed
    assert extractor.calls == []
    assert first_call(resumed_model)["clip_timestamps"] == [2.5, 10.0]
    assert [seg.text for seg in result.state.segments] == [s.text for s in SEGMENTS]


def test_completed_checkpoint_finalizes_without_model(media: SimpleNamespace) -> None:
    work_dir = media.output.parent / f"{media.output.name}.work"
    work_dir.mkdir(parents=True)
    source = SourceFingerprint.from_path(media.input)
    state = CheckpointState(
        source=source,
        options=JobOptions(model="large-v3", input_language=None, output_language="en"),
        audio_duration=10.0,
        language="es",
        language_probability=0.95,
        task="translate",
        segments=[Segment(0.0, 1.0, "Hola")],
        complete=True,
    )
    save_checkpoint(state, work_dir)

    def fail_extractor(input_path: Path, wav_path: Path) -> None:
        raise AssertionError("audio extractor should not be called")

    factory = UnusedFactory()
    logs: list[str] = []
    result = run_pipeline(
        make_config(media),
        log=logs.append,
        model_factory=factory,
        audio_extractor=fail_extractor,
    )
    assert factory.calls == 0
    assert result.completed
    assert result.paused is False
    assert result.resumed is True
    assert media.output.read_text(encoding="utf-8") == ("1\n00:00:00,000 --> 00:00:01,000\nHola\n")
    assert not work_dir.exists()
    assert any("completed checkpoint" in line for line in logs)


def test_empty_audio_finishes_without_loading_model(media: SimpleNamespace) -> None:
    factory = UnusedFactory()
    result = run_pipeline(
        make_config(media, input_language="en"),
        model_factory=factory,
        audio_extractor=FakeExtractor(duration=0.0),
    )
    assert factory.calls == 0
    assert result.completed
    assert media.output.read_text(encoding="utf-8") == ""
    transcript = json.loads(result.transcript_path.read_text(encoding="utf-8"))
    assert transcript["segments"] == []
    assert not result.work_dir.exists()


def test_model_load_error_is_wrapped(media: SimpleNamespace) -> None:
    factory = FakeFactory(RuntimeError("no CUDA device"))
    with pytest.raises(SubtitleError, match="Could not load Whisper model 'large-v3'") as excinfo:
        run_pipeline(make_config(media), model_factory=factory, audio_extractor=FakeExtractor())
    assert "--device cpu --compute-type int8" in str(excinfo.value)
    # Audio/checkpoint remain so a retry on CPU can resume without re-extracting.
    work_dir = media.output.parent / f"{media.output.name}.work"
    assert (work_dir / AUDIO_FILENAME).exists()
    assert (work_dir / CHECKPOINT_FILENAME).exists()


def test_validation_errors(media: SimpleNamespace, tmp_path: Path) -> None:
    with pytest.raises(UnsupportedLanguageError):
        run_pipeline(
            make_config(media, input_language="en", output_language="es"),
            model_factory=UnusedFactory(),
            audio_extractor=UnusedFactory(),
        )

    with pytest.raises(ValidationError, match="does not exist"):
        run_pipeline(
            make_config(media, input_path=tmp_path / "missing.mp4"),
            model_factory=UnusedFactory(),
            audio_extractor=UnusedFactory(),
        )

    with pytest.raises(ValidationError, match="must all be different"):
        run_pipeline(
            make_config(media, output_path=media.input),
            model_factory=UnusedFactory(),
            audio_extractor=UnusedFactory(),
        )

    with pytest.raises(ValidationError, match="beam_size"):
        run_pipeline(make_config(media, beam_size=0))

    with pytest.raises(ValidationError, match="Work directory"):
        file_path = tmp_path / "not-a-dir"
        file_path.write_text("x", encoding="utf-8")
        run_pipeline(make_config(media, work_dir=file_path))

    # An input file named like an internal work file must never be deleted.
    disguised_input = tmp_path / "custom" / AUDIO_FILENAME
    disguised_input.parent.mkdir()
    disguised_input.write_bytes(b"precious input")
    with pytest.raises(ValidationError, match="internal files"):
        run_pipeline(
            make_config(media, input_path=disguised_input, work_dir=disguised_input.parent),
            audio_extractor=UnusedFactory(),
        )
    assert disguised_input.read_bytes() == b"precious input"
