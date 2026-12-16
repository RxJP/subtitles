"""Tests for checkpoint persistence and path helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from subtitles.checkpoint import (
    AUDIO_FILENAME,
    CHECKPOINT_FILENAME,
    atomic_write_text,
    checkpoint_mismatch_reason,
    clear_checkpoint_artifacts,
    default_transcript_path,
    default_work_dir,
    load_checkpoint,
    save_checkpoint,
)
from subtitles.errors import CheckpointError
from subtitles.schema import CheckpointState, JobOptions, Segment, SourceFingerprint


def make_state(**overrides) -> CheckpointState:
    values: dict = {
        "source": SourceFingerprint(path="/media/input.mp4", size=42, mtime_ns=99),
        "options": JobOptions(model="large-v3", input_language="es", output_language="en"),
        "audio_duration": 31.5,
        "language": "es",
        "language_probability": 0.99,
        "task": "translate",
        "segments": [Segment(0.0, 4.2, "Hola"), Segment(4.2, 8.0, "mundo")],
    }
    values.update(overrides)
    return CheckpointState(**values)


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    state = make_state()
    save_checkpoint(state, tmp_path)
    assert (tmp_path / CHECKPOINT_FILENAME).exists()
    loaded = load_checkpoint(tmp_path)
    assert loaded == state
    assert list(tmp_path.glob("*.tmp")) == []


def test_load_missing_checkpoint_returns_none(tmp_path: Path) -> None:
    assert load_checkpoint(tmp_path) is None


def test_load_corrupt_or_invalid_checkpoint_raises(tmp_path: Path) -> None:
    path = tmp_path / CHECKPOINT_FILENAME
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path)

    path.write_text(json.dumps({"version": 999}), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path)


def test_checkpoint_mismatch_reason() -> None:
    state = make_state()
    options = state.options
    assert checkpoint_mismatch_reason(state, state.source, options) is None

    other_source = SourceFingerprint(path="/media/input.mp4", size=43, mtime_ns=99)
    assert "input file" in (checkpoint_mismatch_reason(state, other_source, options) or "")

    other_options = JobOptions(model="small", input_language="es", output_language="en")
    assert "options changed" in (
        checkpoint_mismatch_reason(state, state.source, other_options) or ""
    )


def test_vad_options_round_trip_and_invalidate_checkpoint(tmp_path: Path) -> None:
    options = JobOptions(
        model="large-v3",
        input_language="es",
        output_language="en",
        vad=True,
        vad_threshold=0.7,
        vad_min_silence_ms=500,
        vad_speech_pad_ms=100,
    )
    state = make_state(options=options)
    save_checkpoint(state, tmp_path)
    loaded = load_checkpoint(tmp_path)
    assert loaded is not None
    assert loaded.options == options

    changed_threshold = JobOptions(
        model="large-v3",
        input_language="es",
        output_language="en",
        vad=True,
        vad_threshold=0.3,
        vad_min_silence_ms=500,
        vad_speech_pad_ms=100,
    )
    assert "options changed" in (
        checkpoint_mismatch_reason(loaded, loaded.source, changed_threshold) or ""
    )

    disabled = JobOptions(
        model="large-v3",
        input_language="es",
        output_language="en",
        vad=False,
        vad_threshold=0.7,
        vad_min_silence_ms=500,
        vad_speech_pad_ms=100,
    )
    assert "options changed" in (checkpoint_mismatch_reason(loaded, loaded.source, disabled) or "")


def test_previous_checkpoint_version_is_rejected(tmp_path: Path) -> None:
    payload = make_state().to_dict()
    payload["version"] = 1
    (tmp_path / CHECKPOINT_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError, match="unsupported checkpoint version"):
        load_checkpoint(tmp_path)


def test_atomic_write_replaces_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "result.txt"
    atomic_write_text(target, "first")
    atomic_write_text(target, "second")
    assert target.read_text(encoding="utf-8") == "second"
    assert list(target.parent.glob("*.tmp")) == []


def test_default_paths() -> None:
    output = Path("/out/movie.srt")
    assert default_work_dir(output) == Path("/out/movie.srt.work")
    assert default_transcript_path(output) == Path("/out/movie.transcript.json")
    assert default_transcript_path(Path("/out/movie")) == Path("/out/movie.transcript.json")


def test_clear_checkpoint_artifacts(tmp_path: Path) -> None:
    work_dir = tmp_path / "job.work"
    work_dir.mkdir()
    (work_dir / CHECKPOINT_FILENAME).write_text("{}", encoding="utf-8")
    (work_dir / AUDIO_FILENAME).write_bytes(b"audio")
    (work_dir / ".checkpoint.json.abc.tmp").write_text("tmp", encoding="utf-8")

    clear_checkpoint_artifacts(work_dir)
    assert not work_dir.exists()


def test_clear_checkpoint_artifacts_preserves_unrelated_files(tmp_path: Path) -> None:
    work_dir = tmp_path / "custom"
    work_dir.mkdir()
    (work_dir / CHECKPOINT_FILENAME).write_text("{}", encoding="utf-8")
    keep = work_dir / "notes.txt"
    keep.write_text("mine", encoding="utf-8")

    clear_checkpoint_artifacts(work_dir)
    assert work_dir.is_dir()
    assert keep.read_text(encoding="utf-8") == "mine"
    assert not (work_dir / CHECKPOINT_FILENAME).exists()
